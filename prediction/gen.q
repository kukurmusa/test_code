/ =====================================================================
/ gen.q  -  random NBBO and trade data for the switcher backtest
/ ---------------------------------------------------------------------
/ Replace this file with your own loaders later. Everything downstream
/ only needs these globals, with these columns:
/
/   nbbo    : sym, time (timestamp), bid, ask, bsize, asize
/   trade   : sym, time (timestamp), price, size, flag
/             flag  `L lit continuous   `D dark midpoint (sub-LIS)
/                   `B LIS block        `A closing auction
/   dayinfo : sym, date, regime   (true generator regime - diagnostics only,
/                                  real data has no equivalent)
/
/ Each sym-day is drawn from one regime:
/   `rw  random walk
/   `mom momentum: a slow drift that informed flow trades in the same
/        direction as (so signed flow and volume carry information)
/   `mr  mean reversion: efficient random walk + short-lived deviation
/ =====================================================================

.gen.cfg:`nsym`ndays`d0`qgap`tgap`regimes`rprob`seed!(10;20;2026.01.05;2f;6f;`rw`mom`mr;0.4 0.3 0.3;42)

.gen.nmin:510                              / 08:00-16:30 continuous session, 1-min bins
.gen.t0:0D08:00:00.000000000

/ standard normals (Box-Muller)
.gen.rnorm:{[n] u1:1f-n?1f; u2:n?1f; sqrt[-2f*log u1]*cos 2f*acos[-1f]*u2}
.gen.tanh:{[a] e2:exp 2f*a; (e2-1f)%e2+1f}

/ intraday profiles: w = variance share per minute, v = volume share per minute
.gen.prof:{[]
  t:0.5+til .gen.nmin;
  us:exp -0.5*{x*x}(t-390)%20;            / bump at 14:30 London (US open)
  w:1+(2*exp neg t%30)+(0.5*exp neg (.gen.nmin-t)%30)+0.6*us;
  v:1+(1.5*exp neg t%30)+(2*exp neg (.gen.nmin-t)%45)+0.8*us;
  `w`v!(w%sum w;v%sum v)}

/ AR(1) with unit stationary variance
.gen.ar1:{[n;phi]
  e:.gen.rnorm n;
  (first e),{[phi;a;b](phi*a)+b}[phi]\[first e;sqrt[1-phi*phi]*1_e]}

/ OU path with stationary sd s
.gen.ou:{[n;phi;s]
  e:.gen.rnorm n; u0:s*first e;
  u0,{[phi;a;b](phi*a)+b}[phi]\[u0;s*sqrt[1-phi*phi]*1_e]}

/ minute-boundary price path in intraday-sigma units (511 points, starts at 0)
/ and the informed-flow driver (510 points, unit scale, zero unless momentum)
.gen.path:{[regime;w]
  n:.gen.nmin; sm:sqrt w;
  if[regime=`rw;
    inc:sm*.gen.rnorm n;
    :`path`drift!(0f,sums inc;n#0f)];
  if[regime=`mom;
    b2:0.02; ax:.gen.ar1[n;0.97];
    inc:sm*(sqrt[1-b2]*.gen.rnorm n)+sqrt[b2]*ax;
    inc:inc%sqrt (1-b2)+b2*1.97%0.03;       / keep daily variance close to 1
    :`path`drift!(0f,sums inc;ax)];
  inc:sm*.gen.rnorm n;
  u:.gen.ou[n+1;exp neg log[2]%20;0.12];   / 20-min half-life deviation
  `path`drift!((0f,sums inc)+u-first u;n#0f)}

/ quotes: arrival intensity follows the volume curve; queue sizes lean
/ with the informed-flow driver on momentum days
.gen.quotes:{[rf;d;mids;dn;cw]
  n:.gen.nmin;
  nq:"j"$n*60%.gen.cfg`qgap;
  qm:cw bin nq?1f; qf:nq?1f;
  ix:iasc qm+qf; qm:qm ix; qf:qf ix;
  qt:(d+.gen.t0)+"n"$"j"$1e9*60*qm+qf;
  qmid:(mids qm)+qf*(mids qm+1)-mids qm;
  hs:0.5*1e-4*rf[`sprbp]*qmid*0.7+0.6*nq?1f;
  tk:rf`tick;
  bid:tk*floor (qmid-hs)%tk;
  ask:tk*ceiling (qmid+hs)%tk;
  ask:ask|bid+tk;
  base:rf[`adv]%4000;
  qbs:"j"$1|base*(0.5+nq?1f)*1+0.4*.gen.tanh dn qm;
  qas:"j"$1|base*(0.5+nq?1f)*1-0.4*.gen.tanh dn qm;
  ([] sym:nq#rf`sym; time:qt; bid:bid; ask:ask; bsize:qbs; asize:qas)}

/ continuous trades: lit at the touch, 15% dark at mid
.gen.trades:{[rf;d;dn;cw;qtab]
  n:.gen.nmin;
  nt:"j"$n*60%.gen.cfg`tgap;
  tm:cw bin nt?1f; tf:nt?1f;
  ix:iasc tm+tf; tm:tm ix; tf:tf ix;
  tt:(d+.gen.t0)+"n"$"j"$1e9*60*tm+tf;
  pbuy:0.5+0.25*.gen.tanh dn tm;            / informed flow only on momentum days
  buy:pbuy>nt?1f;
  dark:0.15>nt?1f;
  qi:0|qtab[`time] bin tt;                  / prevailing quote
  qb:qtab[`bid] qi; qa:qtab[`ask] qi;
  px:?[dark;0.5*qb+qa;?[buy;qa;qb]];
  msz:0.75*rf[`adv]%nt;
  sz:"j"$1|msz*(exp (.gen.rnorm nt)-0.5)*1+0.5*abs dn tm;
  ([] sym:nt#rf`sym; time:tt; price:px; size:sz; flag:?[dark;nt#`D;nt#`L])}

/ LIS block prints at mid
.gen.blocks:{[rf;d;mids]
  nb:sum (rf[`blkrate]%100)>100?1f;
  bm:asc nb?.gen.nmin;
  btm:(d+.gen.t0)+"n"$"j"$1e9*60*bm+nb?1f;
  bsz:"j"$rf[`adv]*0.004*exp 0.8*.gen.rnorm nb;
  ([] sym:nb#rf`sym; time:btm; price:mids bm; size:bsz; flag:nb#`B)}

/ closing auction print at 16:35
.gen.auction:{[rf;d;mids]
  apx:(last mids)*1+2e-4*first .gen.rnorm 1;
  asz:"j"$0.25*rf[`adv]*exp 0.3*first .gen.rnorm 1;
  ([] sym:enlist rf`sym; time:enlist d+0D16:35:00.000000000; price:enlist apx; size:enlist asz; flag:enlist `A)}

/ one sym-day: returns quotes, trades and the closing mid
.gen.genDay:{[rf;d;regime;pz]
  pr:.gen.prof[];
  sI:rf[`sigd]*sqrt 0.8;                    / intraday sigma, bp
  pth:.gen.path[regime;pr`w];
  mids:pz*exp 1e-4*sI*pth`path;            / mid at each minute boundary
  dn:pth[`drift]%1e-9|dev pth`drift;
  cw:0f,-1_sums pr`v;
  qtab:.gen.quotes[rf;d;mids;dn;cw];
  trd:.gen.trades[rf;d;dn;cw;qtab],.gen.blocks[rf;d;mids],.gen.auction[rf;d;mids];
  `q`t`close!(qtab;`time xasc trd;last mids)}

/ reference data per sym
.gen.genRef:{[ns]
  ([] sym:`$"S",/:string til ns; px0:20+ns?60f; sigd:120+ns?180f; sprbp:3+ns?12f;
      adv:5e5+ns?2.5e6; tick:ns#0.01; blkrate:1+ns?4f)}

/ build nbbo, trade, dayinfo, genref globals
.gen.genData:{[]
  system "S ",string .gen.cfg`seed;
  rf:.gen.genRef .gen.cfg`nsym;
  ds:.gen.cfg[`d0]+til 2*.gen.cfg`ndays;
  ds:.gen.cfg[`ndays]#ds where 1<("j"$ds) mod 7;            / weekdays only
  cw:0f,-1_sums .gen.cfg`rprob;
  qs:(); ts:(); di:();
  i:0;
  while[i<count rf;
    r:rf i; pz:r`px0; j:0;
    while[j<count ds;
      rg:.gen.cfg[`regimes] (cw bin first 1?1f);
      out:.gen.genDay[r;ds j;rg;pz];
      qs,:enlist out`q; ts,:enlist out`t;
      di,:enlist `sym`date`regime!(r`sym;ds j;rg);
      pz:out[`close]*exp 1e-4*0.5*r[`sigd]*first .gen.rnorm 1;   / overnight move
      j+:1];
    i+:1];
  `nbbo set @[`sym`time xasc raze qs;`sym;`p#];
  `trade set @[`sym`time xasc raze ts;`sym;`p#];
  `dayinfo set di;
  `genref set rf;
  -1 "generated ",string[count nbbo]," quotes, ",string[count trade]," trades, ",string[count di]," sym-days";}
