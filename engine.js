// PICK ROOM 계산 엔진 (app.py / football_value.py / combo.py 를 옮긴 것)
const LEAGUES={E0:'EPL',I1:'세리에A',D1:'분데스리가',F1:'리그앙',SP1:'라리가'};
const RENAME={"Nottm Forest":"Nott'm Forest","MGladbach":"M'gladbach"};
const DAY=864e5, T=s=>Date.parse(s+'T00:00:00Z'), iso=t=>new Date(t).toISOString().slice(0,10);
const store={get(k,d){try{return JSON.parse(localStorage.getItem(k))??d}catch(e){return d}},set(k,v){try{localStorage.setItem(k,JSON.stringify(v));return true}catch(e){return false}}};
let M=[], SCHED=[], PLAYERS=[], FX={}, cache=new Map();

// 경기 행: [div,date,home,away,hg,ag,hst,ast,oh,od,oa]
function mergeRows(rows){
  for(const r of rows){
    if(r[4]==null){FX[r.slice(0,4).join('|')]=[r[8],r[9],r[10]];continue}
    const i=M.findIndex(m=>m[0]===r[0]&&m[2]===r[2]&&m[3]===r[3]&&Math.abs(T(m[1])-T(r[1]))<=5*DAY);
    if(i<0)M.push(r);else M[i]=r.map((v,k)=>v??M[i][k]);
  }
  M.sort((a,b)=>a[1]<b[1]?-1:a[1]>b[1]?1:0);cache.clear();
}
function parseCSV(text){
  const lines=text.replace(/^\uFEFF/,'').split(/\r?\n/).filter(x=>x.trim()), h=lines[0].split(',');
  const col=n=>h.indexOf(n);
  if(['Div','Date','HomeTeam','AwayTeam'].some(n=>col(n)<0))throw new Error('football-data.co.uk 형식의 CSV가 아닙니다');
  return lines.slice(1).map(l=>{const c=l.split(','), s=n=>col(n)<0?'':(c[col(n)]||'').trim(), num=n=>s(n)===''?null:+s(n);
    const d=s('Date').split('/'); if(d.length!==3||!LEAGUES[s('Div')])return null;
    const y=d[2].length===2?'20'+d[2]:d[2];
    return [s('Div'),`${y}-${d[1].padStart(2,'0')}-${d[0].padStart(2,'0')}`,RENAME[s('HomeTeam')]||s('HomeTeam'),RENAME[s('AwayTeam')]||s('AwayTeam'),
      num('FTHG'),num('FTAG'),num('HST'),num('AST'),num('B365H'),num('B365D'),num('B365A')]}).filter(Boolean);
}

// 시간 가중 Dixon-Coles (Adam 최적화)
function fit(train,asof,halfLife=180,sotW=0.4){
  const teams=[...new Set(train.flatMap(r=>[r[2],r[3]]))], idx=new Map(teams.map((t,i)=>[t,i])), n=teams.length;
  let g=0,s=0; for(const r of train)if(r[6]!=null&&r[7]!=null){g+=r[4]+r[5];s+=r[6]+r[7]}
  const conv=g/Math.max(s,1);
  const X=train.map(r=>{const ok=r[6]!=null&&r[7]!=null;return{h:idx.get(r[2]),a:idx.get(r[3]),w:.5**((asof-T(r[1]))/DAY/halfLife),hg:r[4],ag:r[5],
    yh:ok?(1-sotW)*r[4]+sotW*conv*r[6]:r[4],ya:ok?(1-sotW)*r[5]+sotW*conv*r[7]:r[5]}});
  const N=2*n+2, p=new Float64Array(N), m1=new Float64Array(N), m2=new Float64Array(N); p[N-1]=.25;
  const W=X.reduce((a,x)=>a+x.w,0);
  for(let it=1;it<=1500;it++){
    const gr=new Float64Array(N);
    for(const x of X){const lh=Math.exp(p[N-2]+p[N-1]+p[x.h]-p[n+x.a]), la=Math.exp(p[N-2]+p[x.a]-p[n+x.h]);
      const rh=x.w*(lh-x.yh), ra=x.w*(la-x.ya);
      gr[x.h]+=rh;gr[x.a]+=ra;gr[n+x.a]-=rh;gr[n+x.h]-=ra;gr[N-2]+=rh+ra;gr[N-1]+=rh}
    for(let i=0;i<2*n;i++)gr[i]+=2*p[i];
    const lr=.05/(1+it/200); let big=0;
    for(let i=0;i<N;i++){const q=gr[i]/(i<2*n?1:W/10);big=Math.max(big,Math.abs(gr[i]));
      m1[i]=.9*m1[i]+.1*q;m2[i]=.99*m2[i]+.01*q*q;
      p[i]-=lr*(m1[i]/(1-.9**it))/(Math.sqrt(m2[i]/(1-.99**it))+1e-8)}
    if(big<.01)break;
  }
  const c=p[N-2], home=p[N-1];
  const nll=r=>{let f=0;for(const x of X){const lh=Math.exp(c+home+p[x.h]-p[n+x.a]), la=Math.exp(c+p[x.a]-p[n+x.h]);
    let t=1; if(x.hg===0&&x.ag===0)t=1-lh*la*r;else if(x.hg===0&&x.ag===1)t=1+lh*r;else if(x.hg===1&&x.ag===0)t=1+la*r;else if(x.hg===1&&x.ag===1)t=1-r;
    f-=x.w*Math.log(Math.max(t,1e-9))}return f};
  let lo=-.2,hi=.2; for(let i=0;i<40;i++){const a=lo+(hi-lo)/3,b=hi-(hi-lo)/3;nll(a)<nll(b)?hi=b:lo=a}
  const count={}; for(const r of train){count[r[2]]=(count[r[2]]||0)+1;count[r[3]]=(count[r[3]]||0)+1}
  return{att:t=>p[idx.get(t)],dfn:t=>p[n+idx.get(t)],c,home,rho:(lo+hi)/2,count};
}
// 승무패 외 시장. key: 종류:선택:기준선
const HT_SHARE=.441; // 전반 득점 비중 (openfootball 2023-26, 5대 리그)
function matrix(lh,la,rho){
  const pois=l=>{const o=[Math.exp(-l)];for(let k=1;k<11;k++)o.push(o[k-1]*l/k);return o}, ph=pois(lh), pa=pois(la), g=[];let s=0;
  for(let i=0;i<11;i++)for(let j=0;j<11;j++){let v=ph[i]*pa[j];
    if(!i&&!j)v*=1-lh*la*rho;else if(!i&&j===1)v*=1+lh*rho;else if(i===1&&!j)v*=1+la*rho;else if(i===1&&j===1)v*=1-rho;
    g.push([i,j,v]);s+=v}
  return g.map(([i,j,v])=>[i,j,v/s]);
}
const OPTIONS=(()=>{const o=[], add=(group,key,label)=>o.push({group,key,label}), sg=v=>(v>0?'+':'')+v;
  for(const l of [1.5,2.5,3.5]){add('언더/오버',`ou:o:${l}`,`오버 ${l}`);add('언더/오버',`ou:u:${l}`,`언더 ${l}`)}
  add('양팀득점(양득)','bt:y:0','양팀득점 예');add('양팀득점(양득)','bt:n:0','양팀득점 아니오');
  add('전반 승무패','ht:0:0','전반 홈승');add('전반 승무패','ht:1:0','전반 무');add('전반 승무패','ht:2:0','전반 원정승');
  for(const l of [-2,-1,1,2])['승','무','패'].forEach((n,i)=>add('핸디캡 (홈 기준, 3방식)',`hc:${i}:${l}`,`핸디 홈 ${sg(l)} ${n}`));
  for(const side of ['h','a'])for(let q=-8;q<=8;q++){const l=q/4;add(`아시안 핸디캡 (${side==='h'?'홈':'원정'})`,`ah:${side}:${l}`,`AH ${side==='h'?'홈':'원정'} ${sg(l)}`)}
  return o})();
// {w: 적중 확률, push: 환급(적특) 확률, fav: 모델상 우세한 쪽}. 0.25 단위 AH는 양쪽 기준선에 반씩 건 것으로 계산.
function market(rates,key){
  const [type,sel,line]=key.split(':'), L=+line, k=type==='ht'?HT_SHARE:1;
  const g=matrix(rates.lh*k,rates.la*k,type==='ht'?0:rates.rho), sum=f=>g.reduce((a,[i,j,v])=>a+(f(i,j)?v:0),0);
  const three=f=>{const p=[0,1,2].map(n=>sum((i,j)=>{const d=f(i,j);return(d>0?0:d===0?1:2)===n}));return{w:p[+sel],push:0,fav:p[+sel]===Math.max(...p)}};
  if(type==='ht')return three((i,j)=>i-j);
  if(type==='hc')return three((i,j)=>i-j+L);
  if(type==='ou'||type==='bt'){const w=sum((i,j)=>type==='ou'?(sel==='o'?i+j>L:i+j<L):((i>0&&j>0)===(sel==='y')));return{w,push:0,fav:w>=.5}}
  const lines=Math.abs(L*4)%2===1?[L-.25,L+.25]:[L]; let w=0,push=0,lose=0;
  for(const x of lines){const diff=(i,j)=>(sel==='h'?i-j:j-i)+x;
    w+=sum((i,j)=>diff(i,j)>0)/lines.length;push+=sum((i,j)=>diff(i,j)===0)/lines.length;lose+=sum((i,j)=>diff(i,j)<0)/lines.length}
  return{w,push,fav:w>=lose};
}
function rates(m,h,a){return{lh:Math.exp(m.c+m.home+m.att(h)-m.dfn(a)),la:Math.exp(m.c+m.att(a)-m.dfn(h)),rho:m.rho}}
function probs(m,h,a){
  const lh=Math.exp(m.c+m.home+m.att(h)-m.dfn(a)), la=Math.exp(m.c+m.att(a)-m.dfn(h));
  const pois=l=>{const o=[Math.exp(-l)];for(let k=1;k<11;k++)o.push(o[k-1]*l/k);return o}, ph=pois(lh), pa=pois(la), out=[0,0,0];
  for(let i=0;i<11;i++)for(let j=0;j<11;j++){let v=ph[i]*pa[j];
    if(!i&&!j)v*=1-lh*la*m.rho;else if(!i&&j===1)v*=1+lh*m.rho;else if(i===1&&!j)v*=1+la*m.rho;else if(i===1&&j===1)v*=1-m.rho;
    out[i>j?0:i===j?1:2]+=v}
  const s=out[0]+out[1]+out[2];return out.map(v=>v/s);
}
const devig=o=>{const v=o.map(x=>1/x), s=v[0]+v[1]+v[2];return v.map(x=>x/s)};
function model(div,date){
  const k=div+date; if(cache.has(k))return cache.get(k);
  const t=T(date), x=M.filter(r=>r[0]===div&&T(r[1])<t&&T(r[1])>=t-1095*DAY);
  const v=x.length<200?null:{m:fit(x,t),last:x[x.length-1][1]}; cache.set(k,v);return v;
}
function form(team,date){
  return M.filter(r=>(r[2]===team||r[3]===team)&&r[1]<date).slice(-5).map(r=>{const home=r[2]===team, gf=home?r[4]:r[5], ga=home?r[5]:r[4];
    return{date:r[1],opp:home?r[3]:r[2],home,score:gf+'-'+ga,r:gf>ga?'W':gf===ga?'D':'L'}});
}
let useAbsence=true;
function day(date){
  const rows=new Map(), get=(d,h,a)=>{const k=`${d}|${h}|${a}`;if(!rows.has(k))rows.set(k,{div:d,home:h,away:a,time:'',odds:[null,null,null],result:null});return rows.get(k)};
  for(const [d,dt,tm,h,a] of SCHED)if(dt===date)get(d,h,a).time=tm;
  for(const [k,o] of Object.entries(FX)){const [d,dt,h,a]=k.split('|');if(dt===date){const m=get(d,h,a);if(o[0])m.odds=o}}
  for(const r of M)if(r[1]===date){const m=get(r[0],r[2],r[3]);if(r[8])m.odds=[r[8],r[9],r[10]];m.result=[r[4],r[5]]}
  const mine=store.get('odds',{});
  return [...rows.values()].map(m=>{m.id=`${date}|${m.div}|${m.home}|${m.away}`;m.league=LEAGUES[m.div];if(mine[m.id])m.odds=mine[m.id];
    const x=model(m.div,date);m.p=null;m.warn='';
    if(!x||Math.min(x.m.count[m.home]||0,x.m.count[m.away]||0)<10)m.warn='표본 부족';
    else{m.rates=rates(x.m,m.home,m.away);m.adj='';
      if(useAbsence&&m.div==='E0'){const H=absence(m.home,date),A=absence(m.away,date);
        if(H&&A&&(H.names.length||A.names.length)){m.rates.lh*=Math.exp(ABS_ATT*H.att+ABS_DEF*A.def);m.rates.la*=Math.exp(ABS_ATT*A.att+ABS_DEF*H.def);
          m.adj=`결장 반영: ${m.home} ${H.names.length}명, ${m.away} ${A.names.length}명 (${[...H.names,...A.names].join(', ')})`}}
      const g=matrix(m.rates.lh,m.rates.la,m.rates.rho);m.p=[0,0,0];for(const [i,j,v] of g)m.p[i>j?0:i===j?1:2]+=v;if((T(date)-T(x.last))/DAY>21)m.warn=`데이터 낡음(${x.last}까지)`}
    m.form=[form(m.home,date),form(m.away,date)];m.rest=[restDays(m.home,date),restDays(m.away,date)];return m}).sort((a,b)=>(a.div+a.time).localeCompare(b.div+b.time));
}
function bestSlips(cands,maxLegs,lo,hi,mode,minEv,top=3,minLegs=1){
  const c=cands.filter(x=>x.odds>=1.1&&x.odds<=hi), out=[], used=new Set();
  while(out.length<top){
    let pool=c.filter(x=>!used.has(x.match));
    const keep=new Set([x=>x.p,x=>x.e??x.p*x.odds].flatMap(k=>[...pool].sort((a,b)=>k(b)-k(a)).slice(0,30)));
    pool=pool.filter(x=>keep.has(x));
    let best=null;
    const walk=(start,legs,odds,p,e)=>{
      if(legs.length>=minLegs&&odds>=lo&&odds<=hi&&e-1>=minEv){const key=mode==='safe'?[p,e]:[e,p];
        if(!best||key[0]>best.key[0]||(key[0]===best.key[0]&&key[1]>best.key[1]))best={key,legs:[...legs],odds,p,e}}
      if(legs.length===maxLegs)return;
      for(let i=start;i<pool.length;i++){const x=pool[i];if(odds*x.odds>hi||legs.some(l=>l.match===x.match))continue;
        legs.push(x);walk(i+1,legs,odds*x.odds,p*x.p,e*(x.e??x.p*x.odds));legs.pop()}};
    walk(0,[],1,1,1);
    if(!best)break;
    out.push({legs:best.legs,odds:best.odds,p:best.p,ev:best.e-1});best.legs.forEach(l=>used.add(l.match));
  }
  return out;
}
function picks({date,odds,alt={},settings:s}){
  useAbsence=s.use_absence!==false;const mine=Object.assign(store.get('odds',{}),odds);store.set('odds',mine);
  const mode=s.mode==='value'?'value':'safe', w=Math.min(Math.max(+s.model_weight,0),1);
  let floor=(s.min_ev===''?-20:+s.min_ev)/100; if(mode==='value')floor=Math.max(floor,0);
  const c=[];let skipped=0;
  for(const m of day(date)){
    if(!s.leagues.includes(m.div))continue;
    if((!m.odds.every(v=>v>1)&&!(alt[m.id]||[]).length)||!m.p||(m.warn&&!s.allow_stale)){skipped++;continue}
    for(const x of alt[m.id]||[]){const o=OPTIONS.find(y=>y.key===x.key);if(!o||!(x.odds>1))continue;
      const r=market(m.rates,x.key);if(s.fav_only&&!r.fav)continue;
      c.push({match:m.id,key:x.key,odds:x.odds,p:r.w,e:r.w*x.odds+r.push,push:r.push,label:`${m.home} vs ${m.away}`,side:o.label,league:m.league,model:r.w,market:null,result:m.result,warn:m.warn})}
    if(!m.odds.every(v=>v>1))continue;
    const mk=devig(m.odds);
    for(let k=0;k<3;k++)if(!s.fav_only||m.odds[k]===Math.min(...m.odds))c.push({match:m.id,pick:k,odds:m.odds[k],p:w*m.p[k]+(1-w)*mk[k],label:`${m.home} vs ${m.away}`,side:['홈승','무','원정승'][k],league:m.league,model:m.p[k],market:mk[k],result:m.result,warn:m.warn});
  }
  // 2폴·3폴을 각각 한 장씩. 마진이 폴마다 쌓이므로 3폴의 최소 기대값은 폴 수에 비례해 낮춘다.
  const floors={2:floor,3:floor<0?Math.pow(1+Math.max(floor,-1),1.5)-1:floor};
  const sizes=[[2,+s.odds_min,+s.odds_max,s.use2],[3,+s.odds3_min,+s.odds3_max,s.use3]].filter(x=>x[3]);
  const slips=[],none=[];
  for(const [n,lo,hi] of sizes){const [sl]=bestSlips(c,n,lo,hi,mode,floors[n],1,n);if(sl)slips.push(sl);else none.push(n)}
  for(const sl of slips)sl.won=sl.legs.some(l=>!l.result||l.key)?null:sl.legs.every(l=>(l.result[0]>l.result[1]?0:l.result[0]===l.result[1]?1:2)===l.pick);
  return{slips,none,skipped,used:new Set(c.map(x=>x.match)).size};
}
// 선수: [date,team,name,pos,minutes,goals,assists,xg,xa,shots,key_passes,saves,xgc,bps,def,threat,creativity,status,news]
const NUM=['minutes','goals','assists','xg','xa','shots','key_passes','saves','xgc','bps','def_actions','threat','creativity'];
function pctRank(v){const s=[...v].sort((a,b)=>a-b);return v.map(x=>(s.indexOf(x)+1+s.lastIndexOf(x)+1)/2/v.length)}
function squadData(team,date){
  const p=PLAYERS.filter(r=>r[0]<date);
  if(!p.some(r=>r[1]===team))return{players:[],note:'이 팀의 선수 데이터가 없습니다 (현재 EPL만 수록).'};
  const recent={};for(const r of p)(recent[r[1]]??=new Set()).add(r[0]);
  for(const k in recent)recent[k]=[...recent[k]].sort().slice(-6);
  const G=new Map();
  for(const r of p){if(!recent[r[1]].includes(r[0]))continue;const k=r[1]+'|'+r[2];
    let a=G.get(k);if(!a){a={team:r[1],name:r[2],sum:{},byDate:{}};G.set(k,a)}
    a.pos=r[3];NUM.forEach((n,i)=>{const v=r[4+i];if(v!=null)a.sum[n]=(a.sum[n]||0)+v});
    a.byDate[r[0]]=(a.byDate[r[0]]||0)+r[4];a.status=r[17];a.news=r[18]}
  const all=[...G.values()], per=(a,n)=>a.sum[n]==null?null:(n==='xgc'?-1:1)*a.sum[n]/Math.max(a.sum.minutes,1)*90;
  const weights={GK:{saves:1,xgc:1,bps:1},DEF:{def_actions:1,xgc:1,bps:1,xg:.5,xa:.5},MID:{xg:1,xa:1,key_passes:1,creativity:1,def_actions:.7,bps:1},FWD:{xg:2,xa:1,shots:1,threat:1,bps:1}};
  for(const [pos,ws] of Object.entries(weights)){
    const g=all.filter(a=>a.pos===pos&&a.sum.minutes>=90), cols=Object.keys(ws).filter(n=>g.some(a=>per(a,n)!=null));
    if(!cols.length)continue;
    const pc=cols.map(n=>pctRank(g.map(a=>per(a,n)??0)));
    const raw=g.map((a,i)=>cols.reduce((s,n,j)=>s+pc[j][i]*ws[n],0)/cols.reduce((s,n)=>s+ws[n],0));
    pctRank(raw).forEach((q,i)=>{const a=g[i],trust=a.sum.minutes/(a.sum.minutes+180);a.rating=Math.round(50+(q*100-50)*trust)});
  }
  const dates=recent[team], order={GK:0,DEF:1,MID:2,FWD:3}, r2=v=>v==null?null:Math.round(v*100)/100;
  const players=all.filter(a=>a.team===team&&a.sum.minutes>0).map(a=>({name:a.name,pos:a.pos,rating:a.rating??null,minutes:a.sum.minutes,goals:a.sum.goals||0,assists:a.sum.assists||0,
    xg:r2(a.sum.xg),xa:r2(a.sum.xa),trend:dates.map(d=>a.byDate[d]||0),out:!!a.status&&a.status!=='a',news:a.news||''}))
    .sort((a,b)=>(order[a.pos]??4)-(order[b.pos]??4)||b.minutes-a.minutes);
  return{players,note:`최근 ${dates.length}경기 (${dates[0]} ~ ${dates[dates.length-1]})`};
}
function meta(){
  const n=new Date(), today=new Date(n-n.getTimezoneOffset()*6e4).toISOString().slice(0,10), fut=SCHED.map(s=>s[1]).filter(d=>d>=today).sort();
  const last={};for(const r of M)last[LEAGUES[r[0]]]=r[1];
  return{today,default:fut[0]||M[M.length-1][1],last,leagues:LEAGUES};
}

// ---------- 결장 보정 (EPL) ----------
// 계수는 2022-23~2023-24 학습, 2024-25 이후 검증 (실제 미출전 기준 = 효과의 상한). 로그손실 1.0033 -> 1.0001
const ABS_ATT=-0.085, ABS_DEF=0.222;
function absence(team,date){
  const p=PLAYERS.filter(r=>r[1]===team&&r[0]<date); if(!p.length)return null;
  const last=p.reduce((a,r)=>r[0]>a?r[0]:a,''); if((T(date)-T(last))/DAY>21||(T(date)-T(last))<0)return null;
  if(PLAYERS.some(r=>r[1]===team&&r[0]>=date))return null; // 지난 경기에는 현재 부상 정보를 쓰지 않는다
  const dates=[...new Set(p.map(r=>r[0]))].sort().slice(-8), A=new Map();
  for(const r of p){if(!dates.includes(r[0]))continue;const a=A.get(r[2])??{min:0,xgi:0};a.min+=r[4];a.xgi+=(+r[7]||0)+(+r[8]||0);a.pos=r[3];a.status=r[17];a.news=r[18];A.set(r[2],a)}
  const all=[...A.entries()], reg=all.filter(([,a])=>a.min>=45*dates.length), out=reg.filter(([,a])=>['i','s','u'].includes(a.status));
  const def=reg.filter(([,a])=>a.pos==='GK'||a.pos==='DEF'), tot=all.reduce((s,[,a])=>s+a.xgi,0);
  return{att:out.reduce((s,[,a])=>s+a.xgi,0)/Math.max(tot,.1),def:out.filter(([,a])=>a.pos==='GK'||a.pos==='DEF').length/Math.max(def.length,1),names:out.map(([n])=>n)};
}
function restDays(team,date){
  const p=M.filter(r=>(r[2]===team||r[3]===team)&&r[1]<date).pop(); return p?Math.round((T(date)-T(p[1]))/DAY):null;
}
// ---------- 픽 기록장 ----------
// 다리 하나의 환급 배수: 적중=배당, 환급=1, 실패=0, 쿼터 핸디캡은 반씩. 결과를 모르면 null
function legFactor(l){
  const r=M.find(m=>m[0]===l.div&&m[2]===l.home&&m[3]===l.away&&Math.abs(T(m[1])-T(l.date))<=DAY); if(!r)return null;
  const h=r[4],a=r[5], x=h>a?0:h===a?1:2;
  if(!l.key)return x===l.pick?l.odds:0;
  const [type,sel,line]=l.key.split(':'), L=+line;
  if(type==='ou')return(sel==='o'?h+a>L:h+a<L)?l.odds:0;
  if(type==='bt')return((h>0&&a>0)===(sel==='y'))?l.odds:0;
  if(type==='hc'){const d=h-a+L;return(d>0?0:d===0?1:2)===+sel?l.odds:0}
  if(type==='ah'){const lines=Math.abs(L*4)%2===1?[L-.25,L+.25]:[L];
    return lines.reduce((s,q)=>{const d=(sel==='h'?h-a:a-h)+q;return s+(d>0?l.odds:d===0?1:0)/lines.length},0)}
  return null; // 전반: 전반 점수가 없어 직접 입력
}
function payout(e){
  if(e.manual!=null)return e.manual;
  const f=e.legs.map(legFactor); if(f.some(v=>v===0))return 0; if(f.some(v=>v==null))return null;
  const scale=e.odds/e.legs.reduce((a,l)=>a*l.odds,1); // 실제 구매 배당 반영
  const base=f.reduce((a,v)=>a*v,1); return Math.round(e.stake*(f.every((v,i)=>v===e.legs[i].odds)?e.odds:base*Math.min(scale,1)));
}
const marketName=k=>!k?'승무패':{ou:'언더/오버',bt:'양팀득점',ht:'전반',hc:'핸디캡',ah:'아시안 핸디캡'}[k.split(':')[0]];
function monthLoss(list,month){ // 이번 달 손실 (결과 대기 금액은 잃은 것으로 가정)
  return list.filter(e=>e.date.startsWith(month)).reduce((s,e)=>{const p=payout(e);return s+e.stake-(p??0)},0);
}
