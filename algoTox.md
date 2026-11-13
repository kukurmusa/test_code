# Pre-Slice Toxicity & Routing Spec v2 (EMEA Agency Algos)

## 1. Purpose

Before each child slice, choose the action $a = (\text{tactic}, \text{venue}, \text{size})$ with the lowest expected cost to the parent order. The cost covers three risks: getting picked off on passive fills, signalling from our own trading, and not getting filled.

**Tactics:** lit passive (primary or MTF), lit aggressive, dark midpoint (LIS or sub-LIS), periodic auction, conditional or SI.

---

## 2. Conventions

- All costs are in bps and signed by side. **Positive means bad.**
- The reference price is the consolidated EBBO mid.
- For training across stocks, costs are divided by the half-spread. They are converted back to bps for decisions.
- $T$ is the time until the next slice decision. It is the main horizon.

---

## 3. Objective

$$\mathbb{E}[C_a \mid X] = P_a \cdot \left( h_a + \mathbb{E}[M_a \mid \text{fill}, X] + I_a(q) \right) + (1 - P_a) \cdot \text{OppCost}(X)$$

| Term | Definition |
| :--- | :--- |
| $P_a$ | Probability of a fill within $T$, given features $X$ and action $a$ |
| $h_a$ | Spread cost by tactic: $-\tfrac{1}{2}\text{spread}$ for lit passive, $+\tfrac{1}{2}\text{spread}$ for lit aggressive, $\approx 0$ for midpoint or auction; plus fees in every case |
| $M_a$ | Markout cost given a fill |
| $I_a(q)$ | Extra impact caused by our slice of size $q$, compared with not sending it |
| $\text{OppCost}$ | $\mathbb{E}[\text{adverse move over } T] + \kappa \sigma^2 Q_{\text{rem}} T$, where $\kappa$ is set by parent urgency and $Q_{\text{rem}}$ is the remaining parent quantity |

**Decision rule:** $a^* = \arg\min_a \mathbb{E}[C_a \mid X]$, subject to:

- LIS eligibility and dark volume caps
- MES (minimum execution size)
- Parent limit price
- Schedule bounds

If no action is feasible, fall back to the default schedule action.

---

## 4. Models

| Model | Target | Key Inputs |
| :--- | :--- | :--- |
| **Alpha** | $\alpha = \text{Side} \cdot \mathbb{E}[\Delta \text{mid over } T]$ | OFI, OBI, microprice divergence |
| **Fill** | $P(\text{fill} \le T)$ per tactic and venue | Queue length and position, trade arrival rate, spread in ticks, tick-constrained flag |
| **Markout** | $\mathbb{E}[M \mid \text{fill}]$ per tactic and venue | Alpha features, $\text{spread}/\sigma_{1s}$, queue position, venue |
| **Impact** | $I(q)$ | $q / Q_{\text{TOB}}$, realised POV, $\Delta t$ since last fill, levels swept |

Alpha feeds into both the markout model and OppCost.

---

## 5. Features

- **OFI** (Cont–Kukanov–Stoikov), summed over 50–500ms windows:

  $$e_n = q^b_n \mathbb{1}\{P^b_n \ge P^b_{n-1}\} - q^b_{n-1} \mathbb{1}\{P^b_n \le P^b_{n-1}\} - q^a_n \mathbb{1}\{P^a_n \le P^a_{n-1}\} + q^a_{n-1} \mathbb{1}\{P^a_n \ge P^a_{n-1}\}$$

- **OBI** at L1 and L2: $\frac{Q_b - Q_a}{Q_b + Q_a}$. OBI and microprice divergence are multiplied by Side.
- **Spread / $\sigma_{1s}$**, plus queue length and our estimated queue position on each venue.
- **Footprint:**
  - $q / Q_{\text{TOB}}$
  - Realised POV $= V_{\text{filled}} / V_{\text{mkt}}$ since the parent started
  - $\Delta t$ since the last fill
- **Normalisation:** z-score within buckets of 5-minute time-of-day × liquidity, then winsorise at $\pm 3.5$.

---

## 6. Labels

Main horizon is $T$; 1s and 5s are used for diagnostics only.

- **Passive markout (filled orders):**
  $$M = -\text{Side} \cdot \frac{\text{mid}(t_f + T) - \text{mid}(t_f)}{\text{mid}(t_f)} \times 10^4$$
- **Opportunity cost (unfilled orders):**
  $$\text{OppCost} = \text{Side} \cdot \frac{\text{mid}(t + T) - \text{mid}(t)}{\text{mid}(t)} \times 10^4$$
- **Impact:** realised cost minus the predicted counterfactual drift, estimated on the randomised slices.

---

## 7. Training & Validation

- **Exploration:** randomise tactic, venue and size on $\varepsilon\%$ of slices. Log the propensities and use IPW in every model.
- **Validation:** chronological, with purge gaps around each parent's lifetime, and grouped by parent.
- **Calibration:** compare predicted and realised cost by decile, for each venue.

---

## 8. Production

- **Latency:** under 100µs per slice. Use GBDT or linear models, with features precomputed in shared memory or KDB+.
- **Logging:** the chosen action, the cost of every candidate, and the propensities.
- **Monitoring only:** 0–100 inward and outward scores, computed as $S = 100 / (1 + e^{-\lambda z})$ with $\lambda$ set so the 90th percentile maps to 80. Show the old decision matrix as a dashboard view; it no longer drives routing.

---

## Changes from v1

| Removed or changed | Reason |
| :--- | :--- |
| Unsigned inward score → side-signed alpha | The score didn't say which way price would move, so the tactic choice could be wrong |
| Decision matrix as a routing rule → monitoring only | It conflicted with the E[IS] rule and left scores of 60–65 undefined |
| Flat $+\text{spread}/2$ → tactic-specific $h_a$ | Passive orders earn the spread and aggressive orders pay it |
| Unconditional markout → conditional on fill | Adverse selection only shows up once you condition on the fill |
| Undefined P(Fill) and OppCost → explicit models | Together they made up half the objective |
| Fade label → impact against a counterfactual | Fade measured momentum, not our own impact |
| Naive OFI → Cont–Kukanov–Stoikov OFI | The naive version breaks when the best price changes |
| Composite horizon blend → horizon $T$ | Ties the horizon to the decision |
| §7 review guidelines | Not part of the spec |
