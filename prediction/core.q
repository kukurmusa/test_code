/ =====================================================================
/ core.q  -  bars, impact-overlay engine, baseline strategies, backtest
/ ---------------------------------------------------------------------
/ Works the same on random or real data: the historical mid path is the
/ exogenous price, and our own impact is overlaid with a square-root /
/ decaying model. Market volume per minute comes from the trade table,
/ block contra from LIS prints, and the leftover goes into the closing
/ auction print.
/
/ All costs are implementation shortfall vs the arrival mid, in bp,
/ signed so that positive = cost (works for buys and sells).
/ =====================================================================

.core.nmin:510
.core.t0:0D08:00:00.000000000

/ engine + baseline strategy parameters
.core.p:`eta`tau`gam`etaA`sub`blkCap`aggrRef`freeze`dwellMin`en`ex`thr!(
  0.15;     / eta     transient impact: eta*sigma*sqrt(participation)
  10f;      / tau     transient impact decay, minutes
  0.40;     / gam     permanent impact: gam*sigma*sqrt(executed/ADV)
  0.20;     / etaA    auction impact: etaA*sigma*sqrt(leftover/auction volume)
  0.20;     / sub     share of each slice filled at mid in sub-LIS dark
  0.30;     / blkCap  share of an observed LIS print we assume we could have matched
  0.10;     / aggrRef aggressive share of lit fills = POV/aggrRef, capped at 1
  15;       / freeze  minutes neutral after start (improved / continuous)
  5;        / dwellMin minimum minutes in a regime before switching (hysteresis)
  0.75;     / en      hysteresis enter threshold, z units
  0.25;     / ex      hysteresis exit threshold
  0.5)      / thr     single threshold for the switcher as proposed

.core.bfill:{[a] reverse fills reverse a}

/ ---------------------------------------------------------------------
/ 1. one-minute bars per sym/date
/ ---------------------------------------------------------------------
.core.mkBars:{[nq;tr]
  syms:distinct nq`sym;
  dts:distinct `date$nq`time;
  g:([] sym:syms) cross ([] date:dts) cross ([] bar:til 1+.core.nmin);
  g:update time:(date+.core.t0)+"n"$bar*60000000000 from g;
  g:`sym`time xasc g;
  / quote snapshot at the start of each minute
  g:aj[`sym`time;g;select sym,time,bid,ask,bsize,asize from nq];
  g:update bid:fills bid, ask:fills ask, bsize:fills bsize, asize:fills asize by sym,date from g;
  g:update bid:.core.bfill bid, ask:.core.bfill ask, bsize:.core.bfill bsize, asize:.core.bfill asize by sym,date from g;
  g:update mid:0.5*bid+ask from g;
  g:update nmid:next mid by sym,date from g;
  g:delete from g where bar=.core.nmin;
  g:delete from g where null mid;
  / trades, signed against the prevailing mid (lit only; dark at mid is unsignable)
  t2:aj[`sym`time;select sym,time,price,size,flag from tr;select sym,time,bid,ask from nq];
  t2:update date:`date$time, bar:("j"$`minute$time)-480, sgn:signum price-0.5*bid+ask from t2;
  tb:select mvol:sum size where flag in `L`D,
            svol:sum (size*sgn) where flag=`L,
            blkvol:sum size where flag=`B
     by sym,date,bar from t2 where bar within (0;.core.nmin-1), flag<>`A;
  g:g lj tb;
  g:update mvol:0^mvol, svol:0f^svol, blkvol:0^blkvol from g;
  / closing auction print
  au:select apx:size wavg price, avol:sum size by sym,date from t2 where flag=`A;
  g lj au}

/ ADV (all volume), continuous ADV, daily sigma in bp
.core.mkRef:{[g;tr]
  dv:select dvol:sum size by sym,date:`date$time from tr;
  a1:select adv:avg dvol by sym from dv;
  cv:select cvol:sum mvol, rvd:sqrt sum {x*x} 1e4*log nmid%mid by sym,date from g;
  a2:select advc:avg cvol, sigd:(avg rvd)%sqrt 0.8 by sym from cv;
  a1 lj a2}

/ average share of continuous volume per minute, per sym.
/ NOTE: in-sample (includes the test day). Swap in your VP model here.
.core.mkCurve:{[g]
  c:update shr:mvol%sum mvol by sym,date from select sym,date,bar,mvol from g;
  select shr:avg shr by sym,bar from c}

.core.prep:{[nq;tr]
  g:.core.mkBars[nq;tr];
  rf:.core.mkRef[g;tr];
  g:g lj .core.mkCurve g;
  g:g lj rf;
  g:update evol:shr*advc, vfrac:mvol%adv, bfrac:blkvol%adv from g;
  `refd set rf;
  g}

/ ---------------------------------------------------------------------
/ 2. strategies: one parametric decision function, configured per name
/ ---------------------------------------------------------------------
/ mode   `static | `disc (3 regimes) | `cont (continuous)
/ sig    `raw (mid incl. own impact) | `adj (own impact removed)
/ hyst   hysteresis + dwell + opening freeze (disc)
/ flip   reverse the response (AIM mirror)
/ rvden, regime, guard, sprd  -> signal layer (signals.q)

.core.base:`mode`sig`hyst`flip`rvden`regime`guard`sprd!(`static;`adj;0b;0b;0b;0b;0b;0b)

.core.strats:([name:enlist `static] mode:enlist `static; sig:enlist `adj; hyst:enlist 0b; flip:enlist 0b;
               rvden:enlist 0b; regime:enlist 0b; guard:enlist 0b; sprd:enlist 0b)

.core.addStrat:{[nm;chg] `.core.strats upsert (enlist[`name]!enlist nm),.core.base,chg;}

.core.addStrat[`proposed;`mode`sig!(`disc;`raw)]
.core.addStrat[`propAdj;`mode`sig!(`disc;`adj)]
.core.addStrat[`improved;`mode`hyst!(`disc;1b)]
.core.addStrat[`continuous;enlist[`mode]!enlist `cont]
.core.addStrat[`aim;`mode`hyst`flip!(`disc;1b;1b)]

/ hysteresis state machine: s current regime (-1 favour, 0 neutral, 1 adverse)
.core.hyst:{[s;zv;en;ex]
  $[s=0; $[zv>en;1;zv<neg en;-1;0];
    s=1; $[zv<ex; $[zv<neg en;-1;0]; 1];
         $[zv>neg ex; $[zv>en;1;0]; -1]]}

/ returns rate (POV), cap (block share of order), reg, dwell, zema, aggr
.core.decide:{[ctx;st;b;n;midb]
  cfg:ctx`cfg; pp:.core.p;
  den:$[cfg`rvden; .sig.zden[ctx;b;n]; ctx[`sigm]*sqrt 5|n];
  zr:midb%den;                       / move vs arrival incl. own impact
  za:b[`m0]%den;                     / move vs arrival, own impact removed
  zs:$[`raw=cfg`sig; zr; za];
  if[cfg`regime; zs:zs*.sig.persistK[ctx;b;za]];
  frz:n<pp`freeze;
  reg:st`reg; dw:st`dwell; ze:st`zema;
  md:cfg`mode; dir:$[cfg`flip;-1;1];
  rate:0.05; cap:0.10;
  if[md=`disc;
    reg:$[cfg`hyst; .core.hyst[reg;zs;pp`en;pp`ex]; $[zs>pp`thr;1;zs<neg pp`thr;-1;0]];
    if[cfg`hyst; if[dw<pp`dwellMin; reg:st`reg]; if[frz; reg:0]];
    dw:$[reg=st`reg; dw+1; 0];
    rate:0.05+0.02*dir*reg;
    cap:0.10+0.10*dir*reg];
  if[md=`cont;
    ze:$[frz; 0f; ze+(1-xexp[0.5;0.2])*zs-ze];       / 5-min half-life smoothing
    cl:-1f|1f&dir*ze;
    rate:0.05+0.02*cl;
    cap:0.10+0.10*cl;
    reg:$[ze>0.5;1;ze<neg 0.5;-1;0]];
  if[cfg`guard; rate:.sig.guard[ctx;st;b;rate]];
  aggr:1f&rate%pp`aggrRef;
  if[cfg`sprd; aggr:.sig.aggr[ctx;b;rate]];
  `rate`cap`reg`dwell`zema`aggr!(rate;cap;reg;dw;ze;aggr)}

/ ---------------------------------------------------------------------
/ 3. engine: one minute of execution
/ ---------------------------------------------------------------------
.core.step:{[ctx;st;b]
  Q:ctx`Q; R:Q-st[`X]+st`B;
  if[R<=1e-12; :st];
  pp:.core.p; sd:ctx`sd;
  n:b[`bar]-ctx`bar0;
  perm:pp[`gam]*sd*sqrt st`X;
  midb:b[`m0]+perm+st`J;                        / mid incl. our impact, bp vs arrival
  dec:.core.decide[ctx;st;b;n;midb];
  st[`reg]:dec`reg; st[`dwell]:dec`dwell; st[`zema]:dec`zema;
  $[dec[`reg]>0; st[`na]+:1; dec[`reg]<0; st[`nf]+:1; st[`nn]+:1];
  / LIS block: fill at mid, no impact, capped at the regime's share of the order
  f:0f;
  if[b[`bfrac]>0; f:R&(0f|(dec[`cap]*Q)-st`B)&pp[`blkCap]*b`bfrac];
  st[`cost]+:f*midb; st[`B]+:f; R-:f;
  / POV slice (lit + sub-LIS dark)
  qty:R&dec[`rate]*b`vfrac;
  rho:$[b[`vfrac]>0; qty%b`vfrac; 0f];
  dk:exp neg 1%pp`tau;
  st[`J]:(st[`J]*dk)+(1-dk)*pp[`eta]*sd*sqrt rho;
  px:(0.5*b[`m0]+b`m1)+(pp[`gam]*sd*sqrt st[`X]+qty%2)+st[`J]+(1-pp`sub)*dec[`aggr]*b`hs;
  st[`cost]+:qty*px; st[`X]+:qty;
  st}

/ run one order through one strategy config
/ ord: dict with sym, date, bar0, pct (% ADV), side (1 buy, -1 sell)
/ bt : that sym-date's bars
.core.runOrder:{[cfg;ord;bt]
  bt:select from bt where bar>=ord`bar0;
  arr:first bt`mid; sd:first bt`sigd; Q:0.01*ord`pct; sg:ord`side;
  bt:update m0:sg*1e4*(mid%arr)-1, m1:sg*1e4*(nmid%arr)-1, hs:5000*(ask-bid)%arr from bt;
  ctx:`Q`sd`sigm`bar0`side`cfg!(Q;sd;sd*sqrt 0.8%.core.nmin;ord`bar0;sg;cfg);
  s0:`X`B`J`cost`reg`dwell`zema`nf`nn`na!(0f;0f;0f;0f;0;0;0f;0;0;0);
  sN:.core.step[ctx]/[s0;bt];
  / leftover into the closing auction
  L:0f|Q-sN[`X]+sN`B;
  ab:last bt;
  apx:$[null ab`apx; ab`nmid; ab`apx];
  avf:$[null ab`avol; 0.25; ab[`avol]%ab`adv];
  pA:(sg*1e4*(apx%arr)-1)+(.core.p[`gam]*sd*sqrt sN`X)+sN[`J]+.core.p[`etaA]*sd*sqrt L%avf;
  isbp:(sN[`cost]+L*pA)%Q;
  tot:1|sN[`nf]+sN[`nn]+sN`na;
  `isbp`auct`blk`tfav`tneu`tadv!(isbp;100*L%Q;100*sN[`B]%Q;100*sN[`nf]%tot;100*sN[`nn]%tot;100*sN[`na]%tot)}

/ ---------------------------------------------------------------------
/ 4. backtest harness and metrics
/ ---------------------------------------------------------------------
/ random orders: start 08:00 or 12:00, size 0.5/1/2/4 % ADV, buy or sell
.bt.genOrders:{[g;n]
  sd:select distinct sym,date from g;
  o:sd n?count sd;
  update oid:til n, bar0:n?0 240, pct:n?0.5 1 2 4, side:n?-1 1 from o}

/ every order through every strategy, on identical market data (paired)
/ for speed: start q with -s N and change 'each ords' to 'peach ords'
.bt.run:{[g;ords;snames]
  bk:`sym`date xgroup g;
  res:raze {[bk;snames;o]
      bt:flip bk (o`sym;o`date);
      {[bt;o;s] (`oid`strat!(o`oid;s)),.core.runOrder[.core.strats s;o;bt]}[bt;o] each snames
    }[bk;snames] each ords;
  res lj `oid xkey ords}

.bt.cvar:{[v] s:asc v; k:floor 0.95*count s; avg k _ s}       / mean of costliest 5%
.bt.skew:{[v] c:(v-avg v)%dev v; avg c*c*c}
.bt.se:{[v] dev[v]%sqrt count v}
.bt.pbeat:{[v] avg v<0}

/ summary by any grouping, e.g. `strat or `strat`regime or `strat`pct
.bt.summ:{[res;grp]
  g2:(),grp;
  bs:select oid, b0:isbp from res where strat=`static;
  r:update dlt:isbp-b0 from res lj `oid xkey bs;
  ag:`n`meanBp`stdBp`skew`cvar95`dMean`dSe`pBeat`auctPct`blkPct!(
       (count;`i);(avg;`isbp);(dev;`isbp);(.bt.skew;`isbp);(.bt.cvar;`isbp);
       (avg;`dlt);(.bt.se;`dlt);(.bt.pbeat;`dlt);(avg;`auct);(avg;`blk));
  s:0!?[r;();g2!g2;ag];
  ok:g2 except `strat;
  if[0=count ok;
    c0:first exec cvar95 from s where strat=`static;
    :update dCvar:cvar95-c0 from s];
  cb:ok xkey (ok,`cvBase) xcol (ok,`cvar95)#select from s where strat=`static;
  delete cvBase from update dCvar:cvar95-cvBase from s lj cb}
