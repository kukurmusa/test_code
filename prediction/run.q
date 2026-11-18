/ =====================================================================
/ run.q  -  end-to-end: data -> bars -> signals -> backtest -> reports
/ usage:   q run.q            (add -s 4 and switch each->peach in .bt.run for speed)
/ To use real data: skip .gen.genData[] and load your own nbbo and trade
/ tables with the columns described in gen.q (map MMT flags to `L`D`B`A,
/ drop off-book/OTC and late reports). dayinfo only exists for random data.
/ =====================================================================

\P 4
\l gen.q
\l core.q
\l signals.q

/ 1. data (random for now)
.gen.genData[];

/ 2. bars + signals
\t g:.sig.add .core.prep[nbbo;trade]
-1 "bars: ",string count g;

/ 3. signal check: which features predict that a move persists?
gr:g lj `sym`date xkey dayinfo;
-1 "\n--- signal IC vs 30-min persistence target (all days) ---";
show .sig.ic gr;
-1 "\n--- signal IC by true regime (random data only) ---";
show raze {[gr;rg] update regime:rg from .sig.ic select from gr where regime=rg}[gr] each `rw`mom`mr;

/ 4. backtest: identical orders through every strategy
ords:.bt.genOrders[g;500];
snames:exec name from .core.strats;
\t res:.bt.run[g;ords;snames]
res:res lj `sym`date xkey dayinfo;

-1 "\n--- all orders: cost vs arrival (bp), and vs static 5% POV ---";
show `dMean xasc .bt.summ[res;`strat];
-1 "\n--- by true regime ---";
show .bt.summ[res;`strat`regime];
-1 "\n--- by order size (% ADV) ---";
show .bt.summ[res;`strat`pct];
-1 "\n--- by start time ---";
show .bt.summ[res;`strat`bar0];
