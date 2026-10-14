# Target-Close Allocation Optimiser — Full Specification

Rebuild spec for the close-targeting allocation model and its interactive web app. It is written so another LLM or developer can reproduce the model and UI exactly. It covers the problem framing, every equation, discretisation, constants, defaults, UI behaviour, design tokens, and acceptance tests with expected numbers.

Live reference build: https://claude.ai/artifact/MGsAXUPDnaASQpRoaugTfp (single self-contained HTML file, no framework, no external JS).

---

## 1. Problem framing

A close-targeting algo splits a parent order of size `X` between:

- the **continuous session**, from arrival until the auction call, and
- the **closing auction**.

The goal is to **minimise total cost**, not just slippage against the close, while keeping arrival slippage and close slippage "flat" relative to each other.

### 1.1 Benchmark identity

For any order:

```
(avg exec − arrival) = (avg exec − close) + (close − arrival)
```

The last term is the market move from arrival to close. The algo does not control it, and it is roughly zero-mean, so arrival slippage and close slippage can only be equal **in expectation**, not in each realisation. A persistent gap between the two on average reflects drift or client alpha, not algo quality. "Flat" is therefore treated as a diagnostic, not as the objective.

### 1.2 Blended benchmark

```
B_w = w · Arrival + (1 − w) · Close,     w ∈ [0, 1]
```

`w` is the client's tolerance for arrival risk:

- `w = 0`: pure close target.
- `w = 1`: pure arrival target.

### 1.3 Risk against the blended benchmark

With Brownian prices and remaining inventory `R(t)`:

```
Slip vs B_w  = σ ∫ ( R(t) − (1−w)X ) dW_t
Var          = σ² ∫ ( R(t)/X − (1−w) )² dt      (per unit of notional)
```

Risk is zero only if a fraction `w` is executed immediately at arrival and `(1−w)X` is held for the auction. Without impact costs, the risk-neutral corner solution is therefore an auction share of `1 − w`.

### 1.4 Objective

```
min  J = E[cost vs B_w] + (λ/2) · Var
```

This is Almgren-Chriss with a **target inventory line** `(1−w)X` instead of zero. The continuous leg decays from `X` toward the auction quantity `xX`, and the auction takes what remains. The auction share `x` is an output of the optimisation, not a tuning input.

### 1.5 Key modelling points

1. **Close slippage is flattered by your own impact.** A large auction slice moves the print you are measured against. Optimising against the raw closing print pushes volume into the auction and makes results look good on paper. The default objective therefore uses an **impact-adjusted close**: the close that would have printed without the order. The app shows both.
2. **Auction impact is convex and capped.** It is square-root in auction participation, plus a steep quadratic penalty above a participation cap.
3. **Auction volume is uncertain.** It is modelled as lognormal with a coefficient of variation, integrated with Gauss-Hermite quadrature. The uncertainty affects both expected impact and variance.
4. **Not modelled** (candidate extensions, see §9): receding-horizon re-optimisation, leakage/footprint cost, venue cut-offs, imbalance feeds, intraday volatility shape.

---

## 2. Units and conventions

- Prices and costs are in **bps of order notional**. Positive means cost to the order.
- `size` is the order quantity as a fraction of ADV. The UI slider is in % and is divided by 100.
- `σ` (`sigma`) is the **daily** return standard deviation in bps.
- Time is in **fractions of a trading day**. Total continuous session length `L = 8.5` hours.
- `H` is the hours of continuous session remaining at arrival. `S0 = H / L` is the fraction of the day remaining.
- Volume quantities are fractions of ADV.
- `alpha` is the expected adverse drift from arrival to close in bps. Positive means the price moves against the order.

---

## 3. Discretisation and constants

| Symbol | Value | Meaning |
|---|---|---|
| `N` | 60 | Number of continuous time steps from arrival to close |
| `L` | 8.5 | Session length in hours |
| `NX` | 101 | Auction share grid `x ∈ {0, 0.01, …, 1.00}` |
| `KAP` | `[0.01, 0.6, 1.2, 2, 3, 4.5, 6.5, 9]` | Front-loading parameter grid κ (dimensionless, per horizon) |
| GH nodes | `[-2.8569700138728056, -1.3556261799742659, 0, 1.3556261799742659, 2.8569700138728056]` | 5-point Gauss-Hermite nodes, standard-normal scaled |
| GH weights | `[0.011257411327720691, 0.2220759220056126, 0.5333333333333333, 0.2220759220056126, 0.011257411327720691]` | Normalised weights (sum to 1) for expectations under N(0,1) |

The optimiser is a **brute-force grid search** over `NX × NK = 101 × 8 = 808` (allocation, schedule) pairs. Everything except `w`, `λ` and the benchmark mode is precomputed in `build()`, so changing those three is just an argmin over 808 cached values.

---

## 4. Model components

### 4.1 Schedule family (continuous leg)

Normalised Almgren-Chriss hyperbolic decay over the remaining horizon. For each κ:

```
g_κ[j] = sinh( κ · (1 − j/N) ) / sinh(κ),     j = 0..N
```

so `g[0] = 1` and `g[N] = 0`. Small κ (0.01) is effectively linear (TWAP-like in time). Large κ is front-loaded.

Remaining inventory as a fraction of the order, given auction share `x`:

```
R(j)/X = x + (1 − x) · g_κ[j]
```

Fraction executed in step `j` (j = 1..N):

```
f_j = (1 − x) · ( g[j−1] − g[j] )
```

Midpoint remaining fraction in step `j`:

```
rm_j = x + (1 − x) · ( g[j−1] + g[j] ) / 2
```

### 4.2 Intraday continuous volume profile

U-shaped intensity over session fraction `s ∈ [0, 1]` (0 = open, 1 = close):

```
u(s) = 1 + 2.2 · exp(−s / 0.07) + 1.6 · exp(−(1 − s) / 0.06)
```

- Normalise: `tot = ∫₀¹ u(s) ds`, computed with a 1000-point midpoint rule.
- Arrival is at session fraction `s0 = 1 − H/L`.
- Split `[s0, 1]` into `N` equal bins. For bin `i` (0-indexed), integrate `u` with a 6-point midpoint rule.
- Continuous volume in bin `i`, as a fraction of ADV:

```
V[i] = (1 − a) · ( ∫_bin u(s) ds ) / tot
```

`a` is the expected auction share of ADV. The full continuous day sums to `1 − a`.

### 4.3 Continuous temporary impact

Participation in step `j` is `π_j = f_j · size / V[j−1]`. Expected temporary cost, summed over steps and weighted by the fraction traded:

```
temp = Σ_j  f_j · Y_c · σ · sqrt(π_j)
```

Also track `peak = max_j π_j` (peak continuous participation).

### 4.4 Permanent impact

Total permanent impact if the full order were done:

```
permTot = ρ · σ · size
```

It accrues linearly in shares executed. A continuous share executed in step `j` pays the permanent impact already created by earlier executions:

```
permC = Σ_j  f_j · permTot · (1 − rm_j)
```

Auction shares execute after everything else, so each pays the full `permTot`. Their contribution is `x · permTot`.

### 4.5 Half-spread

Paid on continuous shares only:

```
spreadC = (1 − x) · spread / 2
```

The auction is assumed to cross at the print with no spread.

### 4.6 Auction impact on the print

Auction volume is lognormal around its mean `a` with coefficient of variation `cv`:

```
s² = ln(1 + cv²),   s = sqrt(s²)
V_q = a · exp( s · z_q − s²/2 )          for GH node z_q
p_q = x · size / V_q                     (auction participation at node q)

I(p) = Y_a · σ · sqrt(p)  +  pen · σ · ( max(0, (p − cap)/cap) )²

aucMean = Σ_q GH_w[q] · I(p_q)
aucVar  = max(0, Σ_q GH_w[q] · I(p_q)² − aucMean²)
```

At `x = 0`, both are 0. `I` is the displacement of the closing print caused by the order's auction participation. Every auction share pays it, so its arrival-cost contribution is `x · aucMean` and its variance contribution is `x² · aucVar`.

### 4.7 Drift

Expected adverse move from arrival to close is `alpha`, assumed to accrue linearly in time. A continuous share in step `j` pays `alpha · (j − 0.5)/N`. An auction share pays the full `alpha`.

```
driftC = Σ_j  f_j · alpha · (j − 0.5)/N
drift  = driftC + x · alpha
```

### 4.8 Arrival slippage (expected)

```
arrival = spreadC + temp + permC + x · (aucMean + permTot) + driftC + x · alpha
```

### 4.9 Close benchmarks

Print displacement caused by the order:

```
D = permTot + aucMean
```

| Quantity | Formula | Meaning |
|---|---|---|
| Impact-adjusted close slippage | `adj = arrival − alpha` | Against the close that would have printed without the order |
| Headline (raw print) close slippage | `raw = arrival − alpha − D` | Against the actual close, which includes the order's own footprint |

Sanity check: at `x = 1`, `raw = 0` exactly, because auction shares score zero against the print they set.

### 4.10 Risk integrals

With `dt = (H/L)/N` (fraction of a day per step):

```
S1 = Σ_j rm_j · dt
S2 = Σ_j rm_j² · dt
S0 = H / L
```

Variance against the blended benchmark, with `c = 1 − w`:

```
Var = σ² · ( S2 − 2c·S1 + c²·S0 ) + x² · aucVar
```

This is the discrete form of `σ² ∫ (R/X − c)² dt`, plus the auction-impact variance.

### 4.11 Objective

```
c = 1 − w
E = arrival − c · ( alpha + (mode == 'raw' ? D : 0) )
J = E + 0.5 · λ · Var
```

- `mode = 'adj'` (default) measures the close leg against the undisturbed close.
- `mode = 'raw'` measures it against the actual print. This deliberately shows the "benchmark trap".

Optimum: `argmin J` over all 808 (x, κ) pairs. For a **fixed** user-chosen `x`, pick the best κ for that `x` (`bestKappa`).

### 4.12 Reported metrics per (x, κ)

```
x, kappa
arrival, adj, raw, D
E, var, std = sqrt(var)
pen    = 0.5 · λ · var                (risk penalty)
J      = E + pen
spread = spreadC
temp
perm   = permC + x · permTot
auc    = x · aucMean
drift  = driftC + x · alpha
pbar   = x · size / a                 (expected auction participation)
peak                                  (peak continuous participation)
```

### 4.13 Inventory trajectory for plotting

Points: `( −H · (1 − j/N),  (x + (1−x)·g[j]) · 100 )` for `j = 0..N`. Then append `(0, 0)` to show the auction filling the remainder at the close.

### 4.14 Efficient frontier

For fixed `w` and mode, precompute E and Var for every grid point. Sweep 41 values of λ:

- `k = 0`: λ = 0
- `k = 1..40`: λ = `10^( −5 + (k−1) · (log10(0.3) + 5) / 39 )`

For each λ take the argmin of `E + 0.5 λ Var`. Drop consecutive duplicates, then sort by std. Plot `(std, E)` as the frontier line. Also plot a "cloud" of every 2nd grid point as faint dots.

### 4.15 Size sensitivity

- Order sizes: `{1, 2, 4, 6, …, 20}` % ADV.
- For each size, rebuild the model with all other inputs unchanged.
- Find the optimal `x` for `w ∈ {0, 0.5, 1}` at the current λ and mode.
- Computed in a debounced timeout (160 ms) after each input change, because it does 11 full rebuilds.

---

## 5. Inputs and defaults

| Key | Label | Unit | Min | Max | Step | Default | Notes |
|---|---|---|---|---|---|---|---|
| `size` | Order size | % ADV | 0.5 | 25 | 0.5 | 8 | ÷100 internally |
| `sigma` | Daily volatility | bps | 40 | 400 | 5 | 140 | |
| `spread` | Quoted spread | bps | 1 | 30 | 0.5 | 6 | Half paid on continuous shares |
| `aucShare` | Closing auction volume | % ADV | 5 | 40 | 1 | 20 | ÷100 → `a` |
| `aucCV` | Auction volume uncertainty | % CV | 0 | 80 | 1 | 35 | ÷100 → `cv` |
| `horizon` | Session left at arrival | hours | 1 | 8.5 | 0.5 | 6 | `H` |
| `Yc` | Continuous impact Y_c | – | 0.05 | 1 | 0.01 | 0.30 | |
| `Ya` | Auction impact Y_a | – | 0.05 | 1 | 0.01 | 0.20 | |
| `rho` | Permanent impact ρ | – | 0 | 1 | 0.01 | 0.25 | |
| `cap` | Auction participation cap | % of auction | 5 | 40 | 1 | 15 | ÷100 |
| `pen` | Over-cap penalty | – | 0 | 2 | 0.05 | 0.60 | |
| `alpha` | Adverse drift to close | bps | −10 | 15 | 0.5 | 3 | |
| `w` | Arrival weight w | % | 0 | 100 | 5 | 25 | ÷100 |
| `lam` | Risk aversion λ | per bp² | 0 | 0.02 | 0.0005 | 0.004 | |
| `mode` | Close benchmark | toggle | – | – | – | `adj` | `adj` = impact-adjusted, `raw` = raw print |
| `x` | Auction share to test | % | 0 | 100 | 1 | 40 | User's comparison allocation |

All default coefficients are illustrative and must be calibrated to real fills before the numbers are read literally.

---

## 6. Web app specification

### 6.1 Technical constraints

- A single self-contained `.html` file with inline CSS and JS. No frameworks and no chart library: charts are hand-built SVG.
- External resources are limited to Google Fonts (Newsreader 500/600 with optical sizes 6..72, and Instrument Sans 400/500/600).
- Recalculation happens synchronously on every slider `input` event. `build()` plus the argmin take a few ms. The size-sensitivity chart is debounced at 160 ms.
- Charts re-render on window resize, debounced at 120 ms.
- Must work at phone width.

### 6.2 Page structure

```
┌───────────────────────────────────────────────────────────────┐
│ H1: "Where should a close-targeting order trade?"            │
│ Lede paragraph (what the tool does)                           │
├──────────────┬────────────────────────────────────────────────┤
│ Rail (330px, │ Verdict (large serif sentence + sub-paragraph) │
│ sticky)      │ Card: Cost by auction allocation (chart 1)     │
│              │ Trap callout (orange left border)              │
│ Order and    │ ┌───────────────────┬─────────────────────┐    │
│ market       │ │ Cost against risk │ Inventory through   │    │
│ Impact and   │ │ (chart 2)         │ the session (ch. 3) │    │
│ drift        │ └───────────────────┴─────────────────────┘    │
│ Objective    │ Card: Optimal auction share by size (chart 4)  │
│ + benchmark  │ Card: Cost breakdown table                     │
│   toggle     │ <details> Model notes                          │
│ Allocation   │                                                │
│ to test      │                                                │
│ + buttons    │                                                │
└──────────────┴────────────────────────────────────────────────┘
```

- Grid: `330px minmax(0,1fr)`, gap 26px, max width 1320px.
- Below 980px the layout becomes one column and the rail becomes static.
- The two-chart row (`grid2`) collapses to one column below 1100px.

### 6.3 Rail controls

- Three groups (headings in §5 order): "Order and market", "Impact and drift", "Objective".
- Each control is a label (left), a live value `<output>` (right, bold) and a full-width range slider below them. Each row has a tooltip (`title`) explaining the input.
- After the Objective sliders: a two-button segmented toggle "Impact-adjusted" / "Raw print", using `aria-pressed`. The pressed state uses ink background and inverted text.
- "Allocation to test" group: an auction share slider with a magenta (`--opt`) thumb.
- Buttons:
  - **Snap to optimum**: sets `x` to the optimal allocation.
  - **Pure close**: sets `w = 0`.
  - **Balanced**: sets `w = 50`.
  - **Arrival-tilted**: sets `w = 80`.
  - **Reset**: restores all defaults.
- Footnote: "Defaults are illustrative. Calibrate impact and auction coefficients to your own fills."

### 6.4 Verdict block (aria-live)

Headline: `Send {opt.x}% to the auction and trade the rest {pace}.`

Pace by optimal κ:

- `≤ 0.6`: "at an even pace"
- `≤ 3`: "front-loaded"
- otherwise: "heavily front-loaded"

Sub-paragraph:

- Expected cost `E` and std against the blended benchmark.
- If `cho.J − opt.J > 0.05`: "Your {x}% allocation costs {ΔJ} bps more on the objective." Otherwise: "…is at the optimum."
- Auction leg participation `pbar`.
- Raw-print close slippage versus impact-adjusted close slippage at the optimum.

### 6.5 Chart 1: Cost by auction allocation

- **X axis:** auction share 0–100%.
- **Series:** for each `x`, use the best κ for that `x`.
  - Arrival slippage (blue)
  - Impact-adjusted close (teal, dashed)
  - Headline close, raw print (orange)
  - Objective J (ink, thicker)
- **Band:** shaded orange area at 16% opacity between raw and adjusted close. This is the footprint in the print.
- **Vertical lines:** optimum (magenta, dashed, labelled "optimum N%") and the user's allocation (muted, labelled "yours N%").
- **Y range:** bottom `min(lowest value, 0)`. Top `max(40, 2.4 · max(opt.arrival, cho.arrival, opt.J + 10))`, with clipping, so large over-cap values don't flatten the chart.
- Height 340.

### 6.6 Trap callout

Compute the optimum under both `raw` and `adj` modes at the current `w` and λ.

- **Same allocation:** "Benchmark check. At these settings, optimising against the raw closing print and against the undisturbed close pick the same allocation (N%). Increase the order size or the over-cap penalty to see them diverge."
- **Different allocations:** "Benchmark trap. Optimising against the raw closing print would send {xR}% to the auction and report {raw} bps of close slippage. Judged against the undisturbed close, that allocation costs {ΔJ} bps more than the {xA}% optimum, and its arrival slippage is {a1} bps versus {a2} bps. Your own footprint in the print makes the headline number look better as the auction share grows."

`ΔJ` and the arrival figures are evaluated in `adj` mode.

### 6.7 Chart 2: Cost against risk

- X axis: std (bps). Y axis: E (bps).
- Faint dot cloud of grid points, plus the frontier line (blue).
- Optimum marker: filled magenta, labelled "optimum".
- User's allocation marker: hollow ink circle, labelled "yours".
- No hover tooltip. Height 320.

### 6.8 Chart 3: Inventory through the session

- X axis: hours to close, from `−H` to 0. Y axis: remaining %, 0–100.
- Optimal trajectory (magenta) and the user's trajectory (ink).
- Dashed horizontal line at `(1 − w)·100`: the zero-risk inventory.
- Tooltip x label: "{h} h before close", or "At the close".

### 6.9 Chart 4: Optimal auction share by order size

- X axis: 1–20% ADV. Y axis: 0–100%.
- Three lines: `w = 0` (blue), `w = 50%` (violet), `w = 100%` (orange).
- Dashed vertical line at the current order size, labelled "current".
- Height 300.

### 6.10 Cost breakdown table

Columns: (row label) | Your allocation | Optimal | Difference (yours − optimal).

| Section | Rows |
|---|---|
| (header block) | Allocation (shows diff in "pts"), Auction participation, Front-loading κ, Peak continuous participation |
| Expected cost versus arrival (bps) | Half-spread continuous, Temporary impact continuous, Permanent impact, Auction impact on print, Adverse drift, **Arrival slippage** (total row) |
| Close benchmarks (bps) | Impact-adjusted close slippage, Headline close slippage raw print, Print displacement from your trading |
| Objective (bps) | Expected cost versus blended benchmark, Standard deviation of slippage, Risk penalty, **Objective** (total row), 95th percentile cost = `E + 1.645·std` |

- Values use 1 decimal place.
- Section rows span all columns with bold text.
- Total rows have a top border.
- Wrap the table in a horizontal-scroll container for mobile.

### 6.11 Model notes (collapsible `<details>`)

Subsections:

- Benchmark identity
- Risk (formula in `<pre>`)
- Schedule family
- Impact (three formulas in `<pre>`)
- Close benchmarks (four formulas in `<pre>`)
- Limits

The content is a condensed version of §§1, 4 and 9.

### 6.12 Chart helper behaviour

`drawChart(el, cfg)` builds the SVG with these elements:

- **viewBox** width = container width (minimum 300), margins `{l:48, r:14, t:24, b:42}`.
- **"Nice" ticks:** step chosen from {1, 2, 5, 10}×10^k. Target is about 5 y ticks and about 6 x ticks.
- **Gridlines:** a horizontal gridline at each y tick. The zero line is slightly stronger.
- **Axis labels:** y label top-left, x label centred at the bottom.
- **Clipping:** a clip-path around the plot area.
- **Layer order:** cloud, then band, then horizontal dashed lines, then series, then vertical lines, then labels outside the clip, then point markers.
- **Hover:** a transparent hit rect. On `pointermove`, find the nearest x point in each series and show:
  - a vertical guide,
  - dots on each series,
  - a dark tooltip with the x label and each series' value.
- The tooltip flips to the left side near the right edge, and hides on `pointerleave`.
- Legends are HTML: a colour swatch bar per series (dashed swatch for dashed series), placed above each chart.

### 6.13 Design tokens

Typography:

- **Body:** Instrument Sans 15px/1.55 with tabular numerals.
- **H1:** Newsreader 600, `clamp(28px, 4.2vw, 44px)`.
- **Verdict:** Newsreader 500, `clamp(24px, 3.2vw, 36px)`, max 30ch.
- **Card titles:** Newsreader 600, 20px.

| Token | Light | Dark | Use |
|---|---|---|---|
| `--bg` | `#e8ecf1` | `#0b111b` | Page background (cool slate) |
| `--panel` | `#f6f8fb` | `#121b29` | Cards and rail |
| `--ink` | `#0f1a2b` | `#e7ecf3` | Text, objective line |
| `--muted` | `#566377` | `#8d9aae` | Secondary text |
| `--line` | `#ccd4de` | `#243145` | Borders |
| `--soft` | `#dfe5ec` | `#1a2535` | Gridlines, hover |
| `--arr` | `#1d4ed8` | `#7c9cff` | Arrival slippage, frontier |
| `--adj` | `#0a8a78` | `#3fd0b9` | Impact-adjusted close |
| `--raw` | `#d9730d` | `#ffab4f` | Raw-print close, trap callout |
| `--opt` | `#a3205f` | `#ff74ac` | Optimum markers, test slider thumb |
| `--c3` | `#6d4bc2` | `#b69cff` | Third series (w = 50%) |

- Dark mode applies via `@media (prefers-color-scheme: dark)` under `:root:not([data-theme="light"])`, and also via `:root[data-theme="dark"]`.
- Cards: 10px radius, 1px border, no shadow.
- Range sliders: custom 3px track and 15px thumb in ink.
- Focus: visible 2px blue outline.
- Respect safe-area insets.

---

## 7. Reference implementation of the core model (JavaScript)

This is the exact model code used in the app. Port it to Python/numpy or q if preferred; the acceptance tests in §8 should then match to about 0.01 bps.

```javascript
const N=60, L=8.5, NX=101;
const KAP=[0.01,0.6,1.2,2,3,4.5,6.5,9], NK=KAP.length;
const GH_Z=[-2.8569700138728056,-1.3556261799742659,0,1.3556261799742659,2.8569700138728056];
const GH_W=[0.011257411327720691,0.2220759220056126,0.5333333333333333,0.2220759220056126,0.011257411327720691];
const G=KAP.map(k=>{const g=new Float64Array(N+1),d=Math.sinh(k);
  for(let j=0;j<=N;j++)g[j]=Math.sinh(k*(1-j/N))/d;return g;});

function volProfile(a,H){
  const u=s=>1+2.2*Math.exp(-s/0.07)+1.6*Math.exp(-(1-s)/0.06);
  const M=1000;let tot=0;for(let k=0;k<M;k++)tot+=u((k+.5)/M)/M;
  const s0=1-H/L,V=new Float64Array(N);
  for(let i=0;i<N;i++){
    const a0=s0+(1-s0)*i/N,a1=s0+(1-s0)*(i+1)/N;let acc=0;const m=6;
    for(let q=0;q<m;q++)acc+=u(a0+(a1-a0)*(q+.5)/m)*(a1-a0)/m;
    V[i]=(1-a)*acc/tot;
  }
  return V;
}

// p = slider state (raw slider units; % fields divided by 100 here)
function build(p){
  const size=p.size/100,sig=p.sigma,a=p.aucShare/100,cv=p.aucCV/100,H=p.horizon,cap=p.cap/100;
  const V=volProfile(a,H),dtDay=(H/L)/N,permTot=p.rho*sig*size;
  const s2=Math.log(1+cv*cv),s=Math.sqrt(s2);
  const n=NX*NK;
  const T={size,sig,a,alpha:p.alpha,permTot,S0:H/L,H,
    arr:new Float64Array(n),D:new Float64Array(n),S1:new Float64Array(n),S2:new Float64Array(n),
    varI:new Float64Array(n),temp:new Float64Array(n),permC:new Float64Array(n),driftC:new Float64Array(n),
    peak:new Float64Array(n),spreadC:new Float64Array(NX),aucMean:new Float64Array(NX),aucVar:new Float64Array(NX)};
  for(let xi=0;xi<NX;xi++){
    const x=xi/100;T.spreadC[xi]=(1-x)*p.spread/2;
    if(xi===0)continue;
    let m=0,m2=0;
    for(let q=0;q<5;q++){
      const Vq=a*Math.exp(s*GH_Z[q]-s2/2),pq=x*size/Vq;
      let I=p.Ya*sig*Math.sqrt(pq);const ex=Math.max(0,(pq-cap)/cap);I+=p.pen*sig*ex*ex;
      m+=GH_W[q]*I;m2+=GH_W[q]*I*I;
    }
    T.aucMean[xi]=m;T.aucVar[xi]=Math.max(0,m2-m*m);
  }
  for(let xi=0;xi<NX;xi++){
    const x=xi/100;
    for(let ki=0;ki<NK;ki++){
      const g=G[ki],i=xi*NK+ki;
      let temp=0,permC=0,driftC=0,S1=0,S2=0,peak=0;
      for(let j=1;j<=N;j++){
        const f=(1-x)*(g[j-1]-g[j]);
        const rm=x+(1-x)*(g[j-1]+g[j])/2;
        const pi=f*size/V[j-1];
        temp+=f*p.Yc*sig*Math.sqrt(pi);
        permC+=f*permTot*(1-rm);
        driftC+=f*p.alpha*((j-.5)/N);
        S1+=rm*dtDay;S2+=rm*rm*dtDay;
        if(pi>peak)peak=pi;
      }
      T.temp[i]=temp;T.permC[i]=permC;T.driftC[i]=driftC;T.S1[i]=S1;T.S2[i]=S2;T.peak[i]=peak;
      T.varI[i]=x*x*T.aucVar[xi];
      T.arr[i]=T.spreadC[xi]+temp+permC+x*(T.aucMean[xi]+permTot)+driftC+x*p.alpha;
      T.D[i]=permTot+T.aucMean[xi];
    }
  }
  return T;
}

function Jat(T,i,w,lam,mode){
  const c=1-w;
  const E=T.arr[i]-c*(T.alpha+(mode==='raw'?T.D[i]:0));
  const v=T.sig*T.sig*(T.S2[i]-2*c*T.S1[i]+c*c*T.S0)+T.varI[i];
  return E+0.5*lam*v;
}
function optimum(T,w,lam,mode){
  let best=1e18,bi=0;
  for(let i=0;i<NX*NK;i++){const j=Jat(T,i,w,lam,mode);if(j<best){best=j;bi=i;}}
  return {xi:Math.floor(bi/NK),ki:bi%NK,J:best};
}
function bestKappa(T,xi,w,lam,mode){
  let best=1e18,bk=0;
  for(let ki=0;ki<NK;ki++){const j=Jat(T,xi*NK+ki,w,lam,mode);if(j<best){best=j;bk=ki;}}
  return bk;
}
function metrics(T,xi,ki,w,lam,mode){
  const i=xi*NK+ki,x=xi/100,c=1-w;
  const arrival=T.arr[i],D=T.D[i];
  const E=arrival-c*(T.alpha+(mode==='raw'?D:0));
  const varR=T.sig*T.sig*(T.S2[i]-2*c*T.S1[i]+c*c*T.S0)+T.varI[i];
  return {x,xi,ki,kappa:KAP[ki],arrival,adj:arrival-T.alpha,raw:arrival-T.alpha-D,D,E,
    var:varR,std:Math.sqrt(varR),pen:0.5*lam*varR,J:E+0.5*lam*varR,spread:T.spreadC[xi],
    temp:T.temp[i],perm:T.permC[i]+x*T.permTot,auc:x*T.aucMean[xi],drift:T.driftC[i]+x*T.alpha,
    pbar:x*T.size/T.a,peak:T.peak[i]};
}
function trajectory(T,xi,ki){
  const x=xi/100,g=G[ki],pts=[];
  for(let j=0;j<=N;j++)pts.push([-T.H*(1-j/N),(x+(1-x)*g[j])*100]);
  pts.push([0,0]);
  return pts;
}
```

---

## 8. Acceptance tests (default inputs, λ = 0.004)

All other inputs are at the §5 defaults.

| w | mode | optimal x | κ | E (bps) | std (bps) | arrival | raw close | adj close |
|---|---|---|---|---|---|---|---|---|
| 0 | adj | 28% | 0.01 | 16.27 | 49.0 | 19.27 | 1.36 | 16.27 |
| 0.25 | adj | 27% | 0.01 | 16.93 | 28.4 | 19.18 | 1.98 | 16.18 |
| 0.5 | adj | 25% | 1.2 | 17.78 | 27.0 | 19.28 | 3.25 | 16.28 |
| 1 | adj | 20% | 3 | 21.79 | 57.7 | 21.79 | 7.49 | 18.79 |
| 0 | raw | 58% | 0.01 | −33.72 | 77.1 | 62.56 | −33.72 | 59.56 |
| 0.25 | raw | 50% | 0.01 | −7.00 | 44.1 | 39.67 | −22.56 | 36.67 |

Further checks:

- At default w = 25%, J at the optimum = 18.54. Auction participation at the optimum is about 10.8%, and peak continuous participation about 12.9%.
- The user's default allocation `x = 40%` costs about 5.2 bps more on the objective than the 27% optimum.
- At `x = 1`, raw close slippage is exactly 0 in any mode, and arrival is about 450 bps with defaults. That is the over-cap penalty: 8% ADV into a 20% ADV auction is 40% participation against a 15% cap.
- Trap callout on defaults: raw-mode optimum is 50%, its raw close shows −22.6 bps, and it costs 22.8 bps more on the adj objective than the 27% optimum (arrival 39.7 vs 19.2 bps).
- Setting `size = 15` with raw mode: raw optimum 40%, adj optimum 16%.
- Performance: 20 full `build()` calls take about 200 ms in Node.

---

## 9. Known limitations and extension ideas

**Limitations of the current model:**

- Single stock, arithmetic Brownian price, flat intraday volatility.
- A one-parameter schedule family (hyperbolic decay). This is a grid search, not a full dynamic programme.
- Static: the optimum is decided at arrival with no receding-horizon updates.
- Linear drift with no conditional alpha.
- No information leakage or footprint cost. Heavy continuous trading just before the auction cut-off is not penalised.
- No venue cut-offs, randomised uncrossing, closing-price-cross or trade-at-last mechanics. No imbalance feed.
- Over-cap penalty values flow straight into print displacement, so the raw-print figures can become extreme (−100 bps or worse) at large sizes. Read the direction, not the magnitude.

**Extension ideas:**

1. Receding-horizon re-optimisation using intraday volume, volatility and imbalance updates, with the auction slice as a state variable.
2. Size the auction slice off a VP-model **quantile** (e.g. P25–P40) rather than the mean, with an explicit under-fill risk term.
3. A footprint/leakage penalty term in J (e.g. based on participation concentration near the close).
4. Calibrate `Y_c`, `Y_a`, `ρ`, `cap` and `pen` by time bucket and liquidity bucket, using post-close reversion (next open, or the first N minutes of next day) to separate temporary from permanent impact. Use randomised auction-fraction A/B tests for causal estimates.
5. A bucketed "flatness" view: arrival versus close slippage across size, liquidity and volatility buckets, after controlling for side-adjusted drift.
6. An intraday volatility profile (U-shaped σ) in the risk integral.
7. A full DP or QP schedule instead of the parametric family.

---

## 10. Rebuild prompt (paste into another LLM)

> Build a single self-contained HTML web app exactly per the attached specification `target-close-optimiser-spec.md`. Implement the model in §4 (use the reference code in §7 verbatim or port it faithfully), the inputs and defaults in §5, and the UI, charts, table, copy and design tokens in §6. Draw charts as hand-built SVG with hover tooltips, without any chart library. Before finishing, verify the outputs against the acceptance tests in §8.
