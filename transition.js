(function(){
 const button=document.querySelector('#dashboard-button, #home-button');
 const brain=document.querySelector('#brain');
 if(!button||!brain)return;
 let busy=false;

 button.addEventListener('click',function(e){
  if(e.ctrlKey||e.metaKey||e.shiftKey||e.altKey)return;
  e.preventDefault();
  if(busy)return;
  busy=true;

  const destination=button.href;
  if(matchMedia('(prefers-reduced-motion: reduce)').matches){
   location.href=destination;return;
  }

  const rect=brain.getBoundingClientRect();
  const W=innerWidth,H=innerHeight;
  const cx=rect.left+rect.width/2;
  const cy=rect.top+rect.height*.49;
  const overlay=document.createElement('canvas');
  const dpr=Math.min(devicePixelRatio||1,2);
  overlay.width=W*dpr;overlay.height=H*dpr;
  Object.assign(overlay.style,{
   position:'fixed',inset:'0',width:'100%',height:'100%',
   zIndex:'99999',pointerEvents:'all',background:'transparent'
  });
  document.body.appendChild(overlay);
  const c=overlay.getContext('2d');
  c.setTransform(dpr,0,0,dpr,0,0);

  const sample=document.createElement('canvas');
  const sw=180,sh=Math.max(1,Math.round(180*rect.height/rect.width));
  sample.width=sw;sample.height=sh;
  const s=sample.getContext('2d',{willReadFrequently:true});
  s.drawImage(brain,0,0,sw,sh);
  const data=s.getImageData(0,0,sw,sh).data;
  const particles=[];
  for(let y=0;y<sh;y+=2){
   for(let x=0;x<sw;x+=2){
    const i=(y*sw+x)*4;
    if(data[i+3]<65)continue;
    particles.push({
     x:rect.left+x/sw*rect.width,
     y:rect.top+y/sh*rect.height,
     r:1+Math.random()*1.3,
     a:Math.random()*6.283,
     v:.5+Math.random()*1.5,
     delay:Math.random()*.15
    });
   }
  }
  brain.style.visibility='hidden';
  button.style.opacity='0';
  const main=document.querySelector('main');
  const title=main.querySelector('.tag');
  const tagline=main.querySelector('h1');
  if(title)title.style.transition='opacity .65s';
  if(tagline)tagline.style.transition='opacity .65s';
  if(title)title.style.opacity='.2';
  if(tagline)tagline.style.opacity='.2';

  const start=performance.now();
  const clamp=x=>Math.max(0,Math.min(1,x));
  const ease=x=>1-Math.pow(1-clamp(x),3);
  function glow(x,y,r,rgb,alpha){
   if(r<=0)return;
   const g=c.createRadialGradient(x,y,0,x,y,r);
   g.addColorStop(0,`rgba(${rgb},${alpha})`);
   g.addColorStop(.35,`rgba(${rgb},${alpha*.5})`);
   g.addColorStop(1,`rgba(${rgb},0)`);
   c.fillStyle=g;c.beginPath();c.arc(x,y,r,0,6.283);c.fill();
  }
  function draw(now){
   const elapsed=now-start;
   c.clearRect(0,0,W,H);
   const converge=clamp(elapsed/1350);
   const blast=clamp((elapsed-1350)/700);
   if(elapsed<1350){
    const k=ease(converge);
    for(const p of particles){
     const q=ease((converge-p.delay)/(1-p.delay));
     const x=p.x+(cx-p.x)*q;
     const y=p.y+(cy-p.y)*q;
     c.fillStyle=`rgba(255,${Math.round(190+55*q)},${Math.round(100+100*q)},.9)`;
     c.beginPath();c.arc(x,y,p.r*(1-.25*q),0,6.283);c.fill();
    }
    glow(cx,cy,12+65*k,'255,198,65',k);
    glow(cx,cy,3+18*k,'255,250,210',k);
   }else{
    const k=ease(blast);
    c.fillStyle=`rgba(255,240,195,${Math.sin(blast*Math.PI)*.75})`;
    c.fillRect(0,0,W,H);
    for(const p of particles){
     const dist=k*Math.max(W,H)*p.v*.65;
     const x=cx+Math.cos(p.a)*dist;
     const y=cy+Math.sin(p.a)*dist;
     c.fillStyle=`rgba(255,218,125,${1-blast})`;
     c.beginPath();c.arc(x,y,p.r*(1-blast),0,6.283);c.fill();
    }
    glow(cx,cy,30+k*Math.max(W,H)*.7,'255,210,100',1-blast);
   }
   if(elapsed<2050)requestAnimationFrame(draw);
   else location.href=destination;
  }
  requestAnimationFrame(draw);
 });
 window.addEventListener('pageshow',e=>{
  if(e.persisted)location.reload();
 });
})();
