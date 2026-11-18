/ =====================================================================
/ signals.q  -  signals from NBBO + trades, and the strategies that use them
/ ---------------------------------------------------------------------
/ All signals are causal: at the start of minute t they only use quotes
/ up to t and trades up to t-1.
/
/   rvm    live per-minute volatility (bp), EWMA blended with the prior
/   sflow  signed lit volume over the last nFlow minutes / expected volume
/   vsurp  traded volume over the last nFlow minutes / expected volume
/   vr     variance ratio (5-min vs 1-min) over the last nVr minutes:
/          >1 trending, <1 mean-reverting
/   sprel  spread vs its intraday EWMA
/   qimb   queue imbalance at the touch (placement signal; not used by the
/          minute-bar cost model, see note in .sig.aggr)
/   erem   expected remaining continuous volume (fraction of ADV)
/   pace   today's volume vs expected so far
/   rsi, mfi  14-minute RSI and MFI, for comparison in the IC test only
/
/ Strategies added at the bottom:
/   rvDen     continuous switcher, z uses live vol instead of a fixed sigma
/   regime    + scales the switch by a persistence score
/   guard     continuous switcher + completion guard
/   sprdAggr  continuous switcher + spread-aware crossing
/   smart     all of the above
/ =====================================================================

.sig.p:`hlRv`nFlow`nVr`wVr`wFlow`wVs`kMin`maxAuct`hardMax`kSpr!(
  30f;     / hlRv    half-life of the vol EWMA, minutes
  15;      / nFlow   window for signed flow and volume surprise
  60;      / nVr     window for the variance ratio
  0.8;     / wVr     weight on (vr - 1) in the persistence score
  0.8;     / wFlow   weight on flow aligned with the move
  0.4;     / wVs     weight on (vsurp - 1)
  0f;      / kMin    floor on the switch multiplier (0 = neutral; <0 lets it flip to AIM)
  0.10;    / maxAuct target max share of the order left for the auction
  0.15;    / hardMax hard cap on POV when the guard speeds up
  0.5)     / kSpr    elasticity of crossing to relative spread

.sig.add:{[g]
  pp:.sig.p;
  g:update ret1:0f^1e4*log mid%prev mid by sym,date from g;
  / live volatility, blended with the historical prior early in the day
  g:update ewv:ema[1-xexp[0.5;1%pp`hlRv];ret1*ret1] by sym,date from g;
  g:update wt:pp[`hlRv]%pp[`hlRv]+bar from g;
  g:update rvm:sqrt (wt*{x*x} sigd*sqrt 0.8%.core.nmin)+(1-wt)*ewv from g;
  / signed flow and volume surprise over completed minutes
  g:update pmv:0^prev mvol, psv:0f^prev svol, pev:0f^prev evol, pbv:0^prev blkvol by sym,date from g;
  g:update sflow:(msum[pp`nFlow;psv])%1f|msum[pp`nFlow;pev],
           vsurp:(msum[pp`nFlow;pmv])%1f|msum[pp`nFlow;pev] by sym,date from g;
  g:update vsurp:?[bar<5;1f;vsurp] from g;
  / variance ratio
  g:update r5:msum[5;ret1] by sym,date from g;
  g:update vr:(msum[pp`nVr;r5*r5]%5)%1e-9|msum[pp`nVr;ret1*ret1] by sym,date from g;
  g:update vr:?[bar<20;1f;vr] from g;
  / spread state and queue imbalance
  g:update spr:1e4*(ask-bid)%mid from g;
  g:update sprel:spr%prev ema[1-xexp[0.5;1%30f];spr] by sym,date from g;
  g:update sprel:1f^sprel from g;
  g:update qimb:(bsize-asize)%bsize+asize from g;
  / completion: expected remaining volume and today's pace
  g:update erem:(reverse sums reverse evol)%adv, pace:(sums pmv)%1f|sums pev by sym,date from g;
  g:update pace:?[bar<30;1f;pace] from g;
  / RSI and MFI (14 x 1-min), baseline features for the IC comparison
  g:update upm:0f|ret1, dnm:0f|neg ret1 from g;
  g:update eu:ema[1%14;upm], ed:ema[1%14;dnm] by sym,date from g;
  g:update rsi:100*eu%1e-9|eu+ed from g;
  g:update mfp:msum[14;mid*pmv*ret1>0], mfn:msum[14;mid*pmv*ret1<0] by sym,date from g;
  g:update mfi:100*mfp%1e-9|mfp+mfn from g;
  delete wt,pev,upm,dnm,eu,ed,mfp,mfn from g}

/ z denominator from live vol
.sig.zden:{[ctx;b;n] b[`rvm]*sqrt 5|n}

/ persistence multiplier on z: >1 move likely to persist, <1 likely to revert
.sig.persistK:{[ctx;b;za]
  pp:.sig.p;
  fl:ctx[`side]*b[`sflow]*signum za;          / flow pushing in the direction of the move
  ps:(pp[`wVr]*b[`vr]-1)+(pp[`wFlow]*fl)+pp[`wVs]*b[`vsurp]-1;
  pp[`kMin]|2f&1f+ps}

/ completion guard: minimum POV so that at most maxAuct of the order is
/ left for the closing auction, given expected remaining volume
.sig.guard:{[ctx;st;b;rate]
  pp:.sig.p; Q:ctx`Q;
  R:Q-st[`X]+st`B;
  er:b[`erem]*b`pace;
  need:(R-pp[`maxAuct]*Q)%1e-9|er;
  pp[`hardMax]&rate|need}

/ spread-aware crossing: same average aggression, more of it when the
/ spread is tight vs its own norm, less when wide.
/ Queue imbalance (qimb) belongs here too, but its value is intra-minute
/ timing that a 1-minute bar model cannot score; test it on tick data.
.sig.aggr:{[ctx;b;rate]
  pp:.sig.p;
  a:(rate%.core.p[`aggrRef])*xexp[1e-9|b`sprel;neg pp`kSpr];
  0f|1f&a}

.core.addStrat[`rvDen;`mode`rvden!(`cont;1b)]
.core.addStrat[`regime;`mode`rvden`regime!(`cont;1b;1b)]
.core.addStrat[`guard;`mode`guard!(`cont;1b)]
.core.addStrat[`sprdAggr;`mode`sprd!(`cont;1b)]
.core.addStrat[`smart;`mode`rvden`regime`guard`sprd!(`cont;1b;1b;1b;1b)]

/ ---------------------------------------------------------------------
/ signal test: information coefficient vs a persistence target
/ target = forward 30-min return in the direction of the past 30-min move
/ (positive IC = the feature predicts the move continues)
/ ---------------------------------------------------------------------
.sig.ic:{[g]
  h:update rp:1e4*log mid%30 xprev mid, rfw:1e4*log (neg[30] xprev mid)%mid by sym,date from g;
  h:update tgt:rfw*signum rp from h;
  h:update fFlow:sflow*signum rp, fVsurp:vsurp-1, fVr:vr-1, fSpr:sprel-1,
           fRsi:((rsi-50)%50)*signum rp, fMfi:((mfi-50)%50)*signum rp from h;
  h:select from h where bar>=60, not null tgt;
  fs:`fFlow`fVsurp`fVr`fSpr`fRsi`fMfi;
  ([] feature:fs; ic:{[h;f] cor[h f;h`tgt]}[h] each fs; n:count[fs]#count h)}
