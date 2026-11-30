# European Exchange Fee Spec v2 — KDB+/q Cost Calculation

Nov 27, 2026 · @Aashish Pradhan

## 1. Purpose and scope

This spec tells a build agent how to compute explicit venue trading fees for European cash-equity fills in kdb+/q, using our fills and child-order data. It replaces v1. The fee figures come from each venue's published price list (as of 27 Nov 2026), and each one names its source and effective date.

**In scope:** venue execution fees (bps, per-order, per-trade, floors, caps, monthly minimums, LP schemes, message-based tariffs). **Out of scope:** clearing, settlement, CCP fees, UK stamp duty / FTT, market data, connectivity and membership fees.

**How to use it:**

1. Build the input tables in section 2 from fills and child orders. Venue fees are charged per **venue order** (child order, Tag 37), not per algo parent.
2. Load every number in section 4 into the config tables in section 3. Don't hard-code any rate in the q code: tariffs change several times a year.
3. Implement the passes in section 5 and the tests in section 6.
4. Anything marked **UNVERIFIED** in sections 4 and 7 loads with `verified:0b`. Its fees are flagged in the output and kept out of invoice reconciliation until someone confirms the rate.

**Conventions:** 1 bp = 0.0001 × notional. Fees are positive; rebates are negative. All amounts are in the venue's billing currency until the final reporting step.

## 2. Input data

The pipeline reads two event tables (`child_orders`, `fills`) and two reference tables (`instruments`, `fx`). Fees are keyed on the **venue order**. Never group by algo parent: one parent sends many child orders, and each one can trigger a per-order fee or floor.

### 2.1 `child_orders`: one row per venue order per order version

| Column | Type | FIX tag | Notes |
| --- | --- | --- | --- |
| `venue_order_id` | `s` | 37 | Primary key, with `execution_mic`. Stays the same across amends on most venues |
| `order_version` | `j` | venue | Xetra counts volume per order version per day. Increment it on each price/qty amend |
| `cl_ord_id`, `orig_cl_ord_id` | `s` | 11 / 41 | Cancel/replace chain |
| `parent_order_id` | `s` | OMS | Algo parent. Only for attribution, never for fee grouping |
| `member_id` | `s` | 115/49 | Venue member code / legal entity. Tiers and elections key on this |
| `execution_mic` | `s` | 100 | Segment MIC the order was routed to |
| `isin` | `s` |  | Instrument key |
| `side` | `s` | 54 | BME and Wiener charge per side |
| `ord_type` | `s` | 40 | `LIMIT`, `MARKET`, `STOP`, `STOP_LIMIT`, `PEGGED`, `MIDPOINT`. Euronext charges stops on **entry** |
| `tif` | `s` | 59 | `DAY`, `IOC`, `FOK`, `GTC`, `GTD`, `ATC`. Kept separate from `ord_type` |
| `display_type` | `s` | 18/1138 | `LIT`, `HIDDEN`, `ICEBERG` |
| `account_capacity` | `s` | 528 | `AGENCY`, `PRINCIPAL`, `LP`, `MM`, `RMO`, `RETAIL` |
| `scheme_flags` | `S` | venue | Scheme membership on this order, e.g. `` `LSE_LPS`XETRA_LEAN`EQD_APEX`AQUIS_OPTIMX`XETRA_MIDPOINT_SCHEME `` |
| `entry_time`, `trade_date` | `p` / `d` | 60 / 75 |  |
| `chargeable_msgs` | `j` | OMS log | Messages this order generated (new, amend, cancel), counted under the venue's rule (Aquis excludes passive and MaC messages). Includes orders that never filled |
| `executed` | `b` | derived | `1b` if any fill exists |

### 2.2 `fills`: one row per execution (child fill)

| Column | Type | FIX tag | Notes |
| --- | --- | --- | --- |
| `fill_id` | `s` | 17 | Primary key |
| `exec_type` | `s` | 150 | Keep `TRADE` only. Drop busts and corrections (150 = H/G), and apply corrections before costing |
| `venue_order_id`, `execution_mic` | `s` | 37 / 30 | Join to `child_orders` |
| `trade_date`, `exec_time` | `d` / `p` | 75 / 60 |  |
| `isin` | `s` |  |  |
| `qty`, `px` | `f` | 32 / 31 |  |
| `trade_ccy` | `s` | 15 | `GBX` / `GBp` are pence |
| `liquidity_role` | `s` | 851 + venue | `MAKER`, `TAKER`, `AUCTION`, `UNKNOWN` (normalised) |
| `venue_fee_code` | `s` | venue | Raw venue code where sent (e.g. Cboe fee codes). Use it to pick the rule ahead of `liquidity_role` |
| `session_type` | `s` | 625 / venue | `CONTINUOUS`, `OPEN_AUCTION`, `CLOSE_AUCTION`, `VOLATILITY_AUCTION`, `PERIODIC_AUCTION`, `DARK_MID`, `LIS_BLOCK`, `TAL`, `RFQ`, `OFF_BOOK` |
| `hidden_part` | `b` | venue | `1b` if the fill came from a hidden order or the non-displayed reserve of an iceberg |
| `immediate_on_entry` | `b` | derived | `1b` if the fill happened on order entry. LSE waives the hidden premium in that case |
| `contra_same_member` | `b` | venue | Self-match / internalisation flag (Cboe self-match rates, Equiduct technical internalisation) |
| `special_match` | `s` | venue | `NONE`, `OPTIMX_VS_AMP`, `OPTIMX_VS_OPTIMX`, `SWEEP`, `CONDITIONAL`, `TCS_BLOCK` |

### 2.3 Reference tables

- `instruments`: `isin`, `primary_listing_mic`, `quote_unit` (`GBX`, `GBP`, `EUR` …), and venue-specific class flags. Blue chip **is not one global flag**. Store one class per venue family: `euronext_bluechip` (CAC 40, AEX, BEL 20, PSI, SBF 120, AMX, ISEQ 20, OBX, FTSE MIB), `lse_ftse100`, `six_segment` (`BLUE_CHIP`, `MID_SMALL`, `SPARKS`), `xetra_dax`, `bme_ibex35`, `wb_segment` (`PRIME`, `STANDARD`, `DIRECT_PLUS`, `GLOBAL`), `nasdaq_largecap_or_index`, `cboe_alps_bluechip`.
- `fx`: daily `(date, from_ccy, to_ccy, rate)` in **major** units. Apply the sub-unit factor (GBX → GBP = 0.01) separately, so the FX table stays clean. Venues with multi-currency books tier on EUR value: Cboe converts to EUR for tiering, so tier inputs need a EUR conversion even when billing is in GBP.

## 3. Config tables

Every rate lives in config with an effective date. The code looks up the rate in force on each `trade_date` with `aj`. Tariff changes during the period (e.g. Euronext on 1 Sep, 1 Oct and 1 Nov 2026) then cost correctly without a code change.

### 3.1 `venue_map`

`segment_mic` → `operating_mic`, `fee_group`, `billing_ccy`, `tariff_family`. `fee_group` is the tier aggregation key, which is **not** always the operating MIC. All Euronext cash markets (XPAR, XAMS, XBRU, XLIS, XOSL, XMSM, MTAA …) share `EURONEXT`. Cboe UK books share `CBOE_UK`. Aquis tiers its LP fee on UK + EU combined.

### 3.2 `member_elections`

`(member_id, fee_group, effective_from)` → `tariff`. Each venue makes a member choose a tariff for the month, or applies a default:

| fee\_group | Allowed `tariff` values | Default |
| --- | --- | --- |
| `LSE` | `STANDARD`, `LTS_PKG1`, `LTS_PKG1_PROP`, `LTS_PKG2`, `RETAIL_BROKER`, `SMALLCAP_MM` | `STANDARD` |
| `EURONEXT` | `OPT1`, `OPT2A`, `OPT2B`, `RMO`, `OMEGA_OPT1`, `OMEGA_OPT2`, `OMEGA_PILOT`, `SLP`, local schemes (`OSLO_A`, `OSLO_B`, `IRISH_CHAMPION`, `DUBLIN_LOCAL`, `BORSA_CHAMPION_P1`, `BORSA_CHAMPION_P2`) | `OPT1` |
| `XETRA` | `HIGH`, `MEDIUM`, `LOW`, `BASIC` | config |
| `SIX` | `STANDARD`, `BALANCED_STD`, `CL1`, `CL2`, `CL3`, `ALL_IN`, `LPS`, `LPS2` | `STANDARD` |
| `NASDAQ_NORDIC` | `FL1`, `FL2A`, `FL2B`, `AUTOMATED` | config |
| `BME` | `STANDARD`, `LEVEL1`, `LEVEL2`, elected per security group | `STANDARD` |
| `WIENER` | `NO_COMMIT`, `CL1`, `CL2`, `CL3`, `CL4`, `MM` | `NO_COMMIT` |
| `AQUIS` | `SUB_BASIC`, `SUB_T5` … `SUB_T1`, `SUB_UNLIMITED`, `PAYG`, `LP`; MaC: `MAC_FIXED`, `MAC_BPS` | config |
| `EQUIDUCT` | `APEX`, `ZENITH`, `APEX_LP`, `TECH_INTERNAL` | config |

### 3.3 `fee_rules`: one row per fee component

```q
fee_rules:([] rule_id:`symbol$(); effective_from:`date$(); effective_to:`date$();
  fee_group:`symbol$(); segment_mic:`symbol$();       / ` = all segments in group
  tariff:`symbol$(); instr_class:`symbol$();          / ` = any
  session_type:`symbol$(); liquidity_role:`symbol$(); display:`symbol$(); special:`symbol$();
  venue_fee_code:`symbol$();                           / exact code match wins over role match
  bps:`float$();             / variable rate; negative = rebate
  fixed_amt:`float$();       / fixed amount per charge unit
  charge_unit:`symbol$();    / see table below
  min_variable:`float$();    / floor on the variable part only (SIX, BME)
  min_total:`float$();       / floor on fixed+variable per charge unit (LSE 11p, Xetra)
  max_total:`float$();       / cap per charge unit (Wiener, BME hidden, Euronext ETF TCS)
  tiered:`boolean$();        / 1b -> bps comes from volume_tiers
  verified:`boolean$(); source_id:`symbol$())
```

Use `0n` for “none” on `min_*` / `max_total` and fill them before use: floors with `-0w`, caps with `0w` (section 6). Never default a floor to `0f`, or it wipes out rebates.

| `charge_unit` | Meaning | Used by |
| --- | --- | --- |
| `FILL` | Each execution | LSE bps, Cboe, Turquoise, Aquis AMP, SIX (per trade), Nasdaq bps |
| `TRADE_SIDE` | Each trade, each side | Wiener Börse |
| `ORDER_DAY` | Each venue order, once per trading day | LSE 11p floor, Euronext per-order fee |
| `ORDER_DAY_MECH` | Each venue order per day **per mechanism** (auction vs continuous) | Euronext per-order counting |
| `ORDER_VERSION_DAY` | Each order version per day, value summed over partial fills | Xetra |
| `SECURITY_SIDE_DAY` | Each member code × security × side × day | BME order book |
| `ORDER_GROUP` | Fills of one order, charged once | BME SpainAtMid, Aquis AoD message |
| `ORDER_ENTRY` | Charged on order entry, filled or not | LSE IOC/FOK 1p, Euronext stop €0.30 |
| `MESSAGE` | Each chargeable message | Aquis PAYG |
| `MONTH` | Fixed monthly amount | subscriptions, commitments, MaC |

### 3.4 `volume_tiers`

```q
volume_tiers:([] effective_from:`date$(); fee_group:`symbol$(); tariff:`symbol$(); component:`symbol$();
  basis:`symbol$();    / `MONTH_VALUE`MONTH_ORDERS`MONTH_ADD_VALUE`MONTH_REMOVE_VALUE`DAILY_VALUE`ROLLING2M_PASSIVE_SHARE`AVG_DAILY_MSGS
  method:`symbol$();   / `MARGINAL (progressive brackets) | `WHOLE (one rate applies to all volume once a threshold is hit)
  lower:`float$(); upper:`float$(); rate:`float$(); verified:`boolean$(); source_id:`symbol$())
```

### 3.5 `monthly_terms`

`(effective_from, fee_group, tariff, term)` → `amount`, `ccy`. `term` is one of `MIN_FEE` (top up to this), `CAP` (scale down to this), `FIXED` (add) or `SUBSCRIPTION` (add). Examples: Euronext OPT2A €250,000 MIN\_FEE; RMO €200,000 CAP; Xetra HIGH €20,000 MIN\_FEE; Aquis PAYG £2,500 MIN\_FEE; Wiener CL2 €30,000 FIXED.

### 3.6 `sources`

`source_id`, title, URL, effective date. Every `fee_rules`, `volume_tiers` and `monthly_terms` row points to one (section 8).

## 4. Venue fee schedules (checked 27 Nov 2026)

Each row below is one `fee_rules`, `volume_tiers` or `monthly_terms` entry. Rates are in bps unless a currency is shown. **UNVERIFIED** rows load with `verified:0b`. Source ids resolve in section 8.

### 4.1 London Stock Exchange: `XLON`, `AIMX` (GBP) — `LSE_TSPL_20260801`

| Component | Rate | Charge unit | Notes |
| --- | --- | --- | --- |
| Standard value-traded scheme | 0.45 to £3.5bn; 0.35 for the next £5bn; 0.25 above £8.5bn | `FILL`, marginal `MONTH_VALUE` tiers | Cumulative per billing period. AIM uses the same equity tariff |
| Minimum per order | £0.11 | `ORDER_DAY` floor on fixed+variable | Applies on each day an order executes. Doesn't apply to retail broker or qualifying LPS passive fills |
| Hidden / iceberg premium | +0.25 | `FILL` | Hidden orders, the persistent non-displayed part of icebergs, and RLP orders (OwnerType 2). **Not** on visible peaks or on fills `immediate_on_entry` |
| FTSE 100 LPS, qualifying | −0.15 | `FILL` (passive, continuous) | Needs passive share ≥3% of FTSE 100 continuous value **and** BBO SET% ≥5%, assessed at month end. No 11p floor |
| FTSE 100 LPS, passive share ≥0.5% | 0.00 | `FILL` |  |
| FTSE 100 LPS, non-qualifying nominated client | 0.45, min 11p | `FILL` / `ORDER_DAY` | Plus £3,000/month access fee per non-member client |
| FTSE 250 LPS | 0.00 qualifying; 0.45 (min 11p) non-qualifying | `FILL` | Needs passive value ≥75% of the IDs' continuous value |
| RFQ requester / respondent | 0.30 / 0.10 | `FILL` | RFQ value doesn't count toward the standard tiers |
| IOC / FOK order | £0.01 | `ORDER_ENTRY` | Filled or not; other order types free |
| Liquidity Taker Package 1 / 1 Prop / 2 | 0.15 (min 5p) / 0.15 (min 5p) / 0.28 (min 10p) | `FILL` aggressive | Monthly fixed £40,000 / £30,000 / £4,000 |
| Retail broker scheme | 0.00, no minimum | `FILL` | Retail-flagged orders; hidden premium doesn't apply |
| Smaller-company registered MM | 0.20, min 10p | `FILL` | FTSE SmallCap, AIM, SETSqx, SET3 |
| `XLOM`, `XLOX` (non-AIM MTF, RPW) | **UNVERIFIED** |  | No dark/RPW charge in the price list. Confirm with LSE |

### 4.2 Euronext cash markets: `fee_group EURONEXT` (EUR) — `ENX_TFG_20261101`

One tier pool per member group across all Euronext cash markets. Member codes can be aggregated where the parent holds >95%. The group picks one option for all its codes.

| Component | Rate | Charge unit | Notes |
| --- | --- | --- | --- |
| OPT1 per executed order | €0.13 for the first 700k orders; €0.08 for the next 500k; €0.05 after | `ORDER_DAY_MECH`, marginal `MONTH_ORDERS` tiers | Counted once per day per mechanism, however many trades |
| OPT1 value-based | 0.95 to €0.84bn; 0.70 to €2.4bn; 0.63 to €4.2bn; 0.55 to €29.4bn; 0.45 above | `FILL`, marginal `MONTH_VALUE` | In addition to the per-order fee |
| OPT2A blue chip (continuous) | 0.10 + €0.60 minimum per executed order | `FILL` + `ORDER_DAY_MECH` | Monthly minimum €250,000 (`monthly_terms` MIN\_FEE). New members: waived for 12 months |
| OPT2A other (incl. all auctions) | 0.60 + €1.00 minimum per executed order | same |  |
| OPT2B blue chip / other | 0.20 + €1.00 / 0.80 + €1.30 | same | No commitment |
| RMO | 0.95 to €0.5bn; 0.70 to €1.0bn; 0.63 to €1.5bn; 0.55 above; €0 per order | `FILL`, marginal | RMO Option 1 cap €200,000/month with ≥0.55 bps average (`CAP`). Doesn't apply to GEM or TAH |
| Omega OPT1 | 0.30 + €0.30 minimum per order | `FILL` + `ORDER_DAY_MECH` | Continuous lit and sweep-to-lit only |
| Omega OPT2 | €200,000 per month | `MONTH` SUBSCRIPTION |  |
| Omega Pilot | 0.55 up to the firm's historical threshold, 0.20 above | `FILL`, marginal | Threshold is member-specific config |
| Executed IOC / FOK | €0.02 | `ORDER_DAY` | Non-LP |
| Stop / Stop-Limit entry | €0.30 | `ORDER_ENTRY` | Filled or not |
| Executed iceberg | +0.15 | `FILL` | On visible and hidden executed volume |
| Order-to-trade ratio | €0.10 per order above 100:1 | daily, member group | Equities and rights. Excludes LP/MM activity, GEM, TAH, EuroTLX, Borsa Champion equities |
| Block / negotiated / VWAP via TCS (equities) | €1.25 per trade | `FILL` | The 0.15 bps (min €0.75, max €45) rule is ETFs only |
| Oslo Local Champion A / B | 0.70 / 0.50 | `FILL` | B: NOK 400,000/month minimum. Best of Book members 0.65 / 0.45 |
| Irish Champion (Dublin) OPT1 | €0.15 per order + 0.95 to €14m; 0.70 to €40m; 0.63 to €70m; 0.55 to €560m; 0.45 above | `ORDER_DAY_MECH` + marginal | Local Fee Scheme alternative: flat 0.85 for members <€400m/month |
| Borsa Champion (Milan) P1 / P2 | P1 €1 per order (×2/×3/×4 multipliers by order value), €2,167/month min. P2 €7,500 (≤60k orders) or €12,500 sub + €0.60 / €0.30 / €0.25 per order | `ORDER_DAY_MECH` | Optional. Otherwise OPT1 applies. v1's “€0 ticket fee on MTAA/EXGM/MIVX” is **UNVERIFIED** |
| SLP (market maker) | Tier 1 maker −0.20 / taker 0.25; T2 −0.15 / 0.35; T3 maker −0.05; T4 maker 0.00; not met taker 0.60 | `FILL` | Orders free. Needs ≥1% maker share plus presence and BBO tests. Source `ENX_MMLP_20261116`. Table partly garbled: **UNVERIFIED** |

### 4.3 Deutsche Börse Xetra: `XETR` (EUR) — `XETRA_PL_20260701`

Charged per **order version per trading day**, on the summed value of its partial fills. No per-trade cap for equities.

| Tariff | DAX standard | DAX lean | Other instruments | Min per order | Monthly minimum |
| --- | --- | --- | --- | --- | --- |
| HIGH | 0.480 | 0.360 | 0.480 | €0.60 | €20,000 |
| MEDIUM | 0.504 | 0.378 | 0.504 | €0.63 | €5,000 |
| LOW | 0.552 | 0.414 | 0.552 | €0.69 | €2,000 |
| BASIC | 0.720 | 0.540 | 0.720 | €0.90 | €1,000 |

- Lean order rebate (DAX1 and MDX1 lean orders), by accumulated monthly lean order volume: 0% to €250m, 4% to €500m, 8% to €1bn, 12% to €2bn, 16% to €3.75bn, 20% to €7.5bn, 24% to €15bn, 28% to €30bn, 32% above.
- Xetra Midpoint: 0.30 standard. Incentive scheme participants get −0.20 (−0.50 on passive marked orders) and free sweep orders, until 31 Dec 2026: set `effective_to 2026.12.31`.
- Designated Sponsor, LP programme and MM stressed-market refunds are bilateral: configure them per member.
- `XETB` / Scale and auctions: no separate table found. Use the standard models, **UNVERIFIED**.

### 4.4 SIX Swiss Exchange: `XSWX`, `XSWM` (CHF) — `SIX_LOC_20260701`

Two parts per trade: a fixed transaction fee plus an ad valorem fee. No cap for equities.

| Segment / tariff | Transaction fee per trade | Poster | Aggressor | Auction & TAL | Floor (ad valorem) | Monthly minimum |
| --- | --- | --- | --- | --- | --- | --- |
| Blue chip STANDARD | CHF 1.00 | 0.00 | 0.65 | 0.75 | CHF 0.50 (aggressor, auction) | none |
| Blue chip CL1 / CL2 / CL3 | CHF 1.00 | 0.00 | 0.55 / 0.50 / 0.45 | 0.75 | CHF 0.50 | CHF 100k / 175k / 250k |
| Blue chip BALANCED (std / CL1 / CL2 / CL3) | CHF 1.00 | 0.32 / 0.29 / 0.27 / 0.25 (poster and aggressor alike) | same | 0.75 | CHF 0.50 | per CL |
| Blue chip ALL\_IN | CHF 1.00 | 1.00 | 1.00 | 1.00 |  | none |
| Blue chip LPS / LPS2 | CHF 0.00 continuous; CHF 1.00 auction | 0.00 | 0.28 / 0.37 | 0.75 | CHF 0.50 | qualifying |
| Mid/small cap STANDARD | CHF 1.00 | 0.00 | 0.55 | 0.75 | CHF 0.50 | none |
| SwissAtMid blue chip / mid-small | CHF 1.00 | 0.65 / 0.55 | 0.65 / 0.55 |  | CHF 0.50 |  |

- These transaction fees are for the standard interface (STI). The optimised interface (OTI) continuous fee is CHF 0.75 standard and CHF 0.50 / 0.25 / 0.00 for CL1–CL3 (blue chip), and CHF 0.50 for mid/small cap. Store the interface on the member election.
- Quote on Demand (`RFQ`): rates in Annex R, **UNVERIFIED** (v1 said CHF 1.50 per trade).

### 4.5 Nasdaq Nordic: `XSTO` (SEK), `XHEL` (EUR), `XCSE` (DKK) — `NDQ_FL_20260201`

Bps rates are the same on all three exchanges. The per-order fee and the monthly amounts are in local currency.

| bps | FL1 | FL2A | FL2B | AUTOMATED |
| --- | --- | --- | --- | --- |
| Maker | 0.235 | 0.114 | 0.255 | 0.204 |
| Taker | 0.357 | 0.184 | 0.398 | 0.510 |
| Auction / Trading at Closing Price | 0.428 | 0.214 | 0.479 | not stated |
| Internal | 0.296 | 0.143 | 0.326 | 0.357 |
| Nordic@Mid / Mid IOC | 0.235 / 0.357 | 0.114 / 0.184 | 0.255 / 0.398 | 0.204 / 0.510 |

- Per executed order, FL1 maker / taker / auction / internal: SEK 5.07 / 7.59 / 9.11 / 6.33; EUR 0.55 / 0.82 / 0.98 / 0.68; DKK 4.08 / 6.08 / 7.29 / 5.08. FL2A is roughly half (SEK 2.49 / 3.79 / 4.55 / 3.17). FL2B and AUTOMATED have none.
- Monthly: FL1 fixed SEK 8,333 / EUR 900 / DKK 6,750. FL2 minimum SEK 816,000 / EUR 40,800 / DKK 229,500.
- Auction on Demand: 0.20 (internal 0.082), capped per executed order at SEK 92.50 / EUR 10 / DKK 75.
- LPS (large cap and index, consolidated passive share): maker 0.204 → 0.175 (>1%) → 0.125 (>2%) → 0.100 (>3%) → 0.050 (>5%). Taker 0.380 above 1%. Price-setting discounts on top for OMXS30/H25/C25 and Focus Group stocks.

### 4.6 BME / Bolsa de Madrid: `XMAD` (EUR) — `BME_C2_20260801`

Order-book fees are charged per **member code × security × side × trading day**, however many executions. Fee = fixed + max(variable, min on variable).

| Class / tariff | Passive | Aggressive | Auction / TAL | Monthly commitment |
| --- | --- | --- | --- | --- |
| IBEX 35 STANDARD | €0.75 + 0 | €0.75 + 0.65 (min €0.20) | €1.00 + 0.75 (min €0.50) | none |
| IBEX 35 LEVEL1 | €0.35 + 0 | €0.35 + 0.55 (min €0.20) | €1.00 + 0.75 (min €0.50) | €75,000 |
| IBEX 35 LEVEL2 | €0 + 0 | €0 + 0.45 (min €0.20) | €1.00 + 0.75 (min €0.50) | €200,000 |
| Other STANDARD | €1.00 + 0.75 | €1.50 + 1.25 (min €0.62) | €1.50 + 1.25 (min €0.62) | none |
| Other LEVEL1 | €0.25 + 0.50 | €1.00 + 0.75 (min €0.37) | €1.00 + 1.25 (min €0.62) | €50,000 |

- SpainAtMid: per order group, regardless of role. IBEX €0.75 + 0.65 / €0.35 + 0.55 / €0 + 0.45 (min €0.20). Other €1.50 + 1.25 (min €0.62) / €1.00 + 0.75 (min €0.37).
- Hidden orders: +1 bp, capped at €13.40 per order. Execute-or-cancel: 2 bps, min €0.50, max €1.00 per order.
- Blocks / off-book: €2.00 + 0.25, max €11.40, per execution per side per day.
- A commitment shortfall is billed at the committed level, measured on the entity's total monthly fees.

### 4.7 Wiener Börse: `WBAH` and segments (EUR) — `WB_SOF_20260701`

Charged per **trade and side**: fixed + variable, capped at the maximum. Multiple fills of an order are separate trades. `instr_class` = WB market segment.

| Segment / tariff | Continuous | Auction |
| --- | --- | --- |
| Prime NO\_COMMIT | €1.15 + 2.00, max €40 | €2.10 + 3.25, max €70 |
| Prime CL1 | €1.05 + 1.85, max €35 | €1.95 + 3.00, max €65 |
| Prime CL2 | €0.90 + 1.60, max €30 | €1.65 + 2.60, max €60 |
| Prime CL3 | €0.80 + 1.40, max €25 | €1.45 + 2.30, max €55 |
| Prime CL4 | €0.00 + 1.40, max €25 | €1.45 + 2.30, max €55 |
| Prime MM | €0.00 + 0.80, max €10 | €1.50 + 1.00, max €40 |
| Standard / direct market plus, agent | €1.50 + 2.00, max €40 | €4.00 + 5.00, max €70 |
| Direct market, agent | €3.00 + 2.00, max €40 | €4.00 + 5.00, max €70 |
| Global market, agent | €1.50 + 2.00, max €40 | €2.10 + 3.25, max €70 |

Prime commitment fees per month (`FIXED`): CL1 €10,000, CL2 €30,000, CL3 €50,000, CL4 €80,000. Affiliates pay at the highest level any of them elects.

### 4.8 Cboe UK: `BATE`, `CHIX`, `BATD`, `CHID`, `BATP`, `LISX` (GBP billing, EUR tiers) — `CBOE_UK_V38`

Per execution. Match on `venue_fee_code` first. Add and remove tiers are calculated separately on monthly EUR value.

| Book | Component | Rate |
| --- | --- | --- |
| BXE lit (`BATE`) | Displayed add / remove | 0.00 / 0.17 (no rebate) |
| BXE lit | Non-displayed add / remove | 0.295 / 0.17 |
| CXE lit (`CHIX`) | Displayed add, LPS (≥0.5% passive share) | −0.15 to €3bn; −0.175 to €4bn; −0.20 to €5bn; −0.225 above (marginal `MONTH_ADD_VALUE`) |
| CXE lit | A-LPS extra (blue-chip BBO setters) | −0.10 on top. A-LPS-eligible removes are charged at an effective 0.325 |
| CXE lit | Displayed add, non-LPS | 0.00 |
| CXE lit | Displayed remove | 0.30 to €4bn; 0.28 to €5.5bn; 0.26 to €6.5bn; 0.24 above. Removed value above 5× added value pays the base 0.30 |
| CXE lit | Non-displayed add / remove | 0.295 / displayed remove rate |
| CXE lit | Polish, Hungarian, Czech: LPS add / remove | −1.00 / 1.50 |
| Dark (`BATD`, `CHID`) | All executions | 0.30 |
| Periodic (`BATP`) | Standard / lit sweep / self-match per side | 0.20 / 0.27 / 0.075 |
| Closing cross (3C) | Standard / self-match per side | 0.00 (free until further notice) / 0.075 |
| BIDS (`LISX`) | Automated / designated broker via OMS / VWAP IOI / VWAP self-match | 0.295 / 1.50 / 0.20 / 0.075 |
| All | Retail attested | 0.00 |

CXE retail-attested LPS add charges (RLP met / not met): blue chip 0.35 / 0.50; mid cap 0.30 / 0.45; small cap and ETPs 0.275 / 0.40.

### 4.9 Cboe NL: `CEUX`, `CEUD`, `BEUP`, `LISZ` (EUR) — `CBOE_NL_V21`

Same structure as CXE, with wider bands.

| Component | Rate |
| --- | --- |
| Lit displayed add, LPS | −0.15 to €6bn; −0.175 to €9bn; −0.20 to €12bn; −0.225 above; A-LPS −0.10 extra |
| Lit displayed remove | 0.30 to €8bn; 0.28 to €13bn; 0.26 to €16bn; 0.24 above; 1:5 add-to-remove cap |
| Lit non-displayed add | 0.295 |
| Dark / periodic / periodic lit sweep / self-match | 0.30 / 0.20 / 0.27 / 0.075 per side |
| Closing cross | 0.00 |
| BIDS automated / designated broker | 0.295 / 1.50 |

### 4.10 Turquoise: `TRQX`/`TQEX`, `TRQM`/`TQEM`, `TRQA`/`TQEA` — `TQ_7104`, `TQ_7103`, `TQE_24` (**UNVERIFIED**: 2026 schedule not found)

| Book | Component | Rate |
| --- | --- | --- |
| Lit | Standard aggressive | 0.30 |
| Lit | Visible passive | 0.00 (no maker rebate. The non-visible passive part, iceberg reserve and LIS hidden, pays the aggressive rate) |
| Lit | Tiered aggressive (opt-in) | 0.30 to €250m monthly visible aggressive value, then 0.275 to €1bn; higher tiers not retrieved |
| Plato (dark mid) | All business | 0.30. Block Discovery and Plato TAL have no extra charge |
| Plato Lit Auctions | Standard / self-match (Member Priority Matching) / retail | 0.30 / 0.075 / 0.00 |

### 4.11 Aquis: `AQXE`/`AQEU` lit, `AQXD`/`AQED` AMP, `AQXA`/`AQEA` AoD (GBP) — `AQUIS_20260101`

Lit trading is priced by message, not by value. Passive and MaC messages are free. Aggressive lit, AoD and trade-capture messages are chargeable. The schedule quotes every amount in GBP, including the EU entity.

| Component | Rate |
| --- | --- |
| Subscription (`MONTH`), by average daily chargeable messages | Basic £2,500 (≤1k); T5 £6,000 (≤5k); T4 £17,500 (≤15k); T3 £33,000 (≤25k); T2 £55,000 (≤50k); T1 £85,000 (≤100k); Unlimited £120,000 |
| Pay as you go | £0.15 per chargeable message (`MESSAGE`); £2,500/month minimum per venue |
| LP aggressive (rolling 2-month share of Aquis lit passive value, UK+EU) | <1% 0.35; 1–2.5% 0.30; 2.5–5% 0.25; 5–7.5% 0.20; 7.5–12.5% 0.15; ≥12.5% 0.125 (`WHOLE`). Posted flow free; Basic fee is the minimum |
| AMP regular / conditional / Aquis Smart Mid | 0.20 / 0.25 / 0.25 |
| AMP OptimX vs AMP liquidity / vs OptimX liquidity | 0.25 / 1.30 |
| AMP qualified retail | 0.00 |
| Aquis VWAP Match | 0.20 |
| Auction on Demand | Executing orders count as chargeable messages. LPs pay 0.10 on AoD value instead |
| Market at Close | `MAC_FIXED` £35,000/month (unlimited messages) or `MAC_BPS` 0.10 on MaC value |
| Sweep orders | Charged at the rate of the book they execute in |

### 4.12 Equiduct: `EQTB` (EUR) — `EQD_20260401` (**UNVERIFIED** where noted: the source extract was partly garbled)

| Component | Rate |
| --- | --- |
| Apex (retail member) continuous and opening/closing cross | 0.00 |
| Zenith aggressive | 0.30 |
| Zenith volume tiers on **daily** traded value | 0.15 to €10m; 0.10 for the next €10m; 0.05 above €20m. How they combine with 0.30 is **UNVERIFIED** |
| Apex LP aggressing in Zenith | 0.21 aggressive and passive |
| Zenith LP rebate | −0.12 |
| CLOB opening/closing cross, non-Spain | Same fee as the primary market (use that venue's auction rule) |
| CLOB cross, Spain | Select 0.30 / other 1.00 + €1.00 per order, cap €12.60; passive 0.12. **UNVERIFIED** |
| Technical internalisation | Capped at €200,000/year, or €100,000 flat upfront; fair-usage cap €500m/day |

### 4.13 Broker dark / block MTFs: `SGMX`, `SGMU`, `UBSY`, `XUBS`, `XPOS`, `XPAC`, `LIQU`, `LIQH`

Rate cards are bilateral. Load the contracted rates per member. The table ships empty, with `verified:0b`.

## 5. Calculation pipeline

There are five passes. Each fee is written as **one row per component**, so every number traces back to a `rule_id` and a `source_id`.

### Pass 0: normalise and resolve rules

1. Keep `fills` with `exec_type = TRADE`. Apply corrections and drop busts before anything else.
2. Join `fills` → `child_orders` on `(venue_order_id, execution_mic)`, then → `venue_map` on `execution_mic`, then → `instruments` on `isin`.
3. Work out notionals in two currencies: `billing_notional` = qty × px × sub-unit factor × FX(trade → billing), and `tier_notional` in the venue's tier currency (EUR for Cboe UK/NL and Turquoise EU).
4. Look up `tariff` from `member_elections` with `aj` on `(member_id, fee_group, trade_date)`. If none, use the venue's default.
5. Match each fill to its `fee_rules` rows with `aj` on `effective_from`. Precedence, most specific first: `venue_fee_code` → `special` → `display` → `(session_type, liquidity_role)` → `instr_class` → the venue default. Any fill with no rule goes to an `unpriced` table and fails the run (section 6).

### Pass 1: monthly tiers (per `member_id, fee_group, tariff, month`)

Work out each tier basis from section 3.4: monthly value, add value and remove value (Cboe), executed-order count (Euronext per-order fee), daily value (Equiduct, per day), rolling 2-month passive share (Aquis LP), and average daily chargeable messages (Aquis subscription tier).

For `MARGINAL` brackets, the monthly fee and the blended rate are:

```latex
F(V) = \sum_i r_i \cdot \max\left(0, \min(V, U_i) - L_i\right), \qquad r_{\text{eff}} = F(V) / V
```

```q
/ lo, hi, r: vectors of brackets for one (fee_group;tariff;component); v: monthly total
marginalFee:{[v;lo;hi;r] sum r*0f|(v&hi)-lo}
reff:{[v;lo;hi;r] $[v=0;0f;marginalFee[v;lo;hi;r]%v]}
rMarginal:{[v;lo;hi;r] r first where (v>=lo)&v<hi}   / rate of the next unit, for routing/TCA
/ WHOLE method: one rate applies to all volume once a threshold is hit
rWhole:{[v;lo;hi;r] r last where v>=lo}
```

- Apply `r_eff` to every fill in the month, so fill fees add up exactly to the invoice. Report `rMarginal` beside it, because the next unit's cost is what matters for venue choice.
- **Month to date:** before month end, `V` = month-to-date volume (or a projection), and output rows carry `provisional:1b`. At month end, re-run the month and write the true-up as a separate component.
- Market-share tiers (LSE LPS, Cboe LPS eligibility, Aquis LP, Nasdaq LPS, Euronext SLP) need venue totals that aren't in our data. Read them from `venue_market_totals(fee_group, month, measure, value)`. If missing, use the non-qualifying rate and flag `share_unknown:1b`.

### Pass 2: per fill and per trade

For each fill and each matched rule whose `charge_unit` is `FILL` or `TRADE_SIDE`:

```q
rate: ?[tiered; r_eff; bps]                       / bps, rebates negative
var:  billing_notional * rate * 1e-4
var:  ?[null min_variable; var; var | min_variable]  / SIX, BME floor on the variable part only
raw:  fixed_amt + var                                 / SIX CHF 1.00, Wiener base fee, TCS EUR 1.25
fee:  (0w ^ max_total) & (-0w ^ min_total) | raw     / caps and floors; null-safe
```

Surcharges are their own matched rules, each a separate component: LSE hidden +0.25, Euronext iceberg +0.15, BME hidden +1 bp (capped at €13.40 per order, so its unit is `ORDER_GROUP`).

### Pass 3: per order, per day, per mechanism, per security-side-day

Group the fills of each rule by its charge unit, then add the fixed amount and apply floors once per unit:

| `charge_unit` | Group-by key | Logic |
| --- | --- | --- |
| `ORDER_DAY` | `venue_order_id, execution_mic, trade_date` | LSE: `max(0.11; sum of that order's FILL fees)`. Skip it when any fill is LPS-qualifying or retail broker. Euronext IOC/FOK €0.02 |
| `ORDER_DAY_MECH` | + `mechanism` (`AUCTION` vs `CONTINUOUS`) | Euronext per-order fee: the tiered rate from Pass 1 (`MONTH_ORDERS`), or the OPT2 / Omega minimum per order |
| `ORDER_VERSION_DAY` | `venue_order_id, order_version, trade_date` | Xetra: `max(min_total; sum(value) × bps)`. No cap |
| `SECURITY_SIDE_DAY` | `member_id, isin, side, trade_date, role` | BME: `fixed + max(sum(value) × bps; min_variable)` |
| `ORDER_GROUP` | `venue_order_id` | BME SpainAtMid and hidden cap; Aquis AoD = 1 chargeable message |

Then push each unit's fee down to its fills, weighted by `billing_notional`. If the notional sum is 0, split it equally. So `sum fill_fee` per unit equals the unit fee exactly.

`ORDER_ENTRY` and `MESSAGE` fees come from `child_orders`, **including orders that never filled** (LSE IOC/FOK 1p, Euronext stop €0.30, Aquis PAYG 15p per message). Write them to `order_costs`. Allocate them to the parent's fills only for TCA, under `alloc:` `` `PARENT_NOTIONAL ``.

### Pass 4: monthly terms

Per `member_id, fee_group, tariff, month`, in this order:

1. Add `SUBSCRIPTION` and `FIXED` terms: Aquis tier fee (the tier picked from average daily chargeable messages), Aquis MaC £35,000, Omega OPT2 €200,000, Wiener commitment fee, Nasdaq FL1 fixed fee, LSE Liquidity Taker package.
2. Daily Euronext OTR: `0.10 * 0 | orders - 100 * trades`, by member group and day, over the scoped markets.
3. `MIN_FEE`: top up to the minimum (Euronext OPT2A €250k, Xetra model minimum, Aquis £2,500, SIX CL minimum, BME commitment, Nasdaq FL2 minimum).
4. `CAP`: scale down to the cap (Euronext RMO €200k, but not below the 0.55 bps average).
5. Spread each monthly amount over that month's fills, weighted by `billing_notional`, as component `MONTHLY_ALLOC`. Keep it separate from the variable cost in reports.

### Output

`fill_costs:([] fill_id; venue_order_id; parent_order_id; member_id; execution_mic; trade_date; component; rule_id; source_id; amount; billing_ccy; amount_rpt; rpt_ccy; bps_of_notional; r_marginal; verified; provisional; alloc)`

Plus `order_costs` (order-entry and message fees) and `monthly_costs` (Pass 4 before allocation), so the three reconcile to the venue invoice.

## 6. Edge cases, validation and tests

The build is done when every test below passes on a month of real fills and the totals reconcile to one venue invoice per family.

**Edge cases the code must handle**

- **Nulls in floors and caps.** In q, `0n & x` is `0n`. Fill caps with `0w` and floors with `-0w`. A `0f` floor wipes out maker rebates.
- **Rebates under floors.** The LSE 11p floor doesn't apply to LPS-qualifying passive fills or the retail scheme. Elsewhere, apply floors to the order's net fee only where the rule says so.
- **Vector conditionals.** Use `?[c;a;b]` over columns, not `$[c;a;b]`. Guard every division: `?[0=d;0f;n%d]`.
- **Order-level fields on a fill-level table.** Take `first chargeable_msgs by venue_order_id`, never `sum` over fills.
- **GTC / multi-day orders.** The LSE floor and the Euronext and Xetra per-order fees apply on each day the order executes.
- **Euronext mechanism split.** One order filled in the auction and in continuous trading pays the per-order fee twice.
- **Pence.** `GBX` / `GBp` × 0.01 before any bps or the 11p floor. Assert that no GBP-billed fill has `billing_notional` > 100× its expected size.
- **Tariff changes mid-month.** Rules switch on `trade_date` through `aj`. Monthly tiers keep accumulating across the change unless the venue says they reset.
- **Unfilled orders.** Order-entry and message fees exist with no fill. Don't drop them in the join.

**Tests**

| # | Test | Expected |
| --- | --- | --- |
| T1 | LSE order, 3 fills, total £1,000, standard tariff | Fee £0.11 (0.45 bps × £1,000 = £0.045 < 11p), split 3 ways by notional |
| T2 | LSE order, £100,000 hidden, filled on entry | 0.45 bps only = £4.50; no hidden premium |
| T3 | LSE £5bn month | £157,500 + £52,500 = £210,000; r\_eff 0.42 bps; r\_marginal 0.35 |
| T4 | Euronext OPT1 order filled in the open auction and in continuous trading | Two per-order fees |
| T5 | Euronext month with 800,000 executed orders | 700,000 × €0.13 + 100,000 × €0.08 = €99,000 |
| T6 | SIX blue chip, CHF 10,000 aggressor, standard | CHF 1.00 + max(0.65 bps × 10,000; 0.50) = CHF 1.65 |
| T7 | SIX blue chip, CHF 10m aggressor | CHF 1.00 + CHF 650; no cap |
| T8 | Wiener prime, €1m continuous, no commitment | min(€1.15 + €200; €40) = €40 per side |
| T9 | Xetra HIGH, DAX standard order, €5,000 over 2 partial fills | max(0.48 bps × 5,000; 0.60) = €0.60 once |
| T10 | BME IBEX 35 STANDARD, 4 aggressive fills in one security, one side, one day, €20,000 total | €0.75 + max(€1.30; €0.20) = €2.05 once |
| T11 | Cboe CXE LPS member, €2bn displayed adds in the month | All adds at −0.15 bps (first tier) |
| T12 | Aquis PAYG member, 10,000 chargeable messages in the month | max(£1,500; £2,500) = £2,500 |
| T13 | Any fill with no matching rule | Run fails and lists it in `unpriced` |
| T14 | Reconciliation | sum(`fill_costs`) + sum(`order_costs`) + unallocated `monthly_costs` = invoice, within rounding |

**Reporting checks:** fee bps per venue per month against the previous month (flag moves > 20%), share of notional on `verified:0b` rules, and the count of `provisional` rows after month end (should be 0).

## 7. Open items before go-live

These need a person to confirm them. Until then their rules ship with `verified:0b`.

- [ ] **Member elections:** which tariff each of our member codes is on, per venue (section 3.2). The spec can't infer them.
- [ ] **Turquoise:** get the current TGHL and TGHE tariff schedules. v1 cited “v3.1, effective 1 Sep 2026”, which couldn't be found; section 4.10 uses Jan 2025 / Apr 2024 figures.
- [ ] **Cboe UK / NL:** confirm the 8 Sep 2025 price lists are still current (Cboe still lists them).
- [ ] **Euronext Option 2:** is the €0.60 / €1.00 / €1.30 a minimum per order or an add-on per order?
- [ ] **Euronext SLP tiers:** re-read section 2.1.2 of the MM/LP guide. The extract was partly garbled.
- [ ] **Euronext Milan:** confirm whether MTAA, EXGM and MIVX carry the OPT1 per-order fee, or whether we're on a Borsa Champion package.
- [ ] **Euronext Growth (ALXP, ALXB, ALXL):** confirm they fall under OPT1.
- [ ] **Equiduct:** confirm how Zenith's daily tiers combine with the 0.30 bps aggressive fee, and the Spain auction rule.
- [ ] **SIX Quote on Demand:** pull Annex R rates.
- [ ] **Xetra:** Scale / Freiverkehr (`XETB`, `XETS`) and any auction-specific rates; our LP / Designated Sponsor refund agreements.
- [ ] **LSE `XLOM` / `XLOX`:** charges for the non-AIM MTF and the RPW book.
- [ ] **Broker MTFs:** load the contracted rates for Sigma X, UBS MTF, POSIT and Liquidnet.
- [ ] **Market totals:** a monthly feed of venue totals for market-share tiers (LSE LPS, Cboe LPS, Aquis LP, Nasdaq LPS, Euronext SLP).
- [ ] **Aquis EU billing currency:** the schedule quotes GBP only. Confirm what the AQEU invoice currency is.

## 8. Sources

Load these into the `sources` table. Each was opened on 27 Nov 2026. The verification sheet behind this spec: [European exchange fee schedule — verified vs spec](https://claude.ai/artifact/QrKSBQcu7XEZro355Ddaxd).

| source\_id | Document | Effective |
| --- | --- | --- |
| `LSE_TSPL_20260801` | [LSE Trading Services Price List](https://www.londonstockexchange.com/content/dam/lse/en_us/documents/fees/trading-services-price-list-1-august-2026.pdf) | 1 Aug 2026 |
| `LSE_TSPL_20250101` | [LSE Trading Services Price List](https://docs.londonstockexchange.com/sites/default/files/documents/trading-services-price-list-january-2025.pdf) (RFQ tier exclusion) | 1 Jan 2025 |
| `ENX_TFG_20261101` | [Euronext Cash Markets Trading Fee Guide](https://www.euronext.com/sites/default/files/2026-11/Euronext%20Cash%20Markets%20Trading%20Fee%20Guide_Effective%2001NOV2026.pdf) | 1 Nov 2026 |
| `ENX_MMLP_20261116` | [Euronext Market Maker & LP Trading Fee Guide](https://www.euronext.com/sites/default/files/2026-11/Market%20Maker%20Liquidity%20Provider%20Trading%20Fee%20Guide%20Euronext%20Cash%20Markets_Effective%2016NOV2026_0.pdf) | 16 Nov 2026 |
| `XETRA_PL_20260701` | [FWB / Xetra Price List](https://www.cashmarket.deutsche-boerse.com/resource/blob/2689138/e542a15e7eceb12a38ab8f4616a74da4/data/2026_07_27_dbag_preisv_t7_xontro_en.pdf) | 1 Jul 2026 |
| `SIX_LOC_20260701` | [SIX List of Charges under the Trading Rules](https://www.ser-ag.com/dam/downloads/regulation/trading/directives/loc-tr-en.pdf) | 1 Jul 2026 |
| `NDQ_FL_20260201` | [Nasdaq Nordic Cash Market Fee List](https://www.nasdaq.com/docs/2026/01/01/nasdaq-nordic-cash-market-fee-list-february-01-2026.pdf) | 1 Feb 2026 |
| `BME_C2_20260801` | [Bolsa de Madrid Circular 2/2026, Tarifas](https://www.bolsasymercados.es/dam/descargas/regulacion/renta-variable/bolsa-madrid/circular/2026/circular2-2026-tarifas-de-bolsa-de-madrid.pdf) | 1 Aug 2026 |
| `WB_SOF_20260701` | [Schedule of Fees of Wiener Börse AG](https://www.wienerborse.at/uploads/u/cms/files/legal/general-terms-and-conditions/en-agb-4.pdf) | 1 Jul 2026 |
| `CBOE_UK_V38` | [Cboe UK Trading Price List v3.8](https://cdn.cboe.com/resources/participant_resources/CboeUK_TradingPricing_8th_September_2025.pdf) | 8 Sep 2025 |
| `CBOE_NL_V21` | [Cboe NL Trading Price List v2.1](https://cdn.cboe.com/resources/participant_resources/CboeNL_TradingPricing_8th_September_2025.pdf) | 8 Sep 2025 |
| `TQ_7104` | [Turquoise Tariff Schedule v7.10.4](https://docs.londonstockexchange.com/sites/default/files/documents/Turquoise%20Tariff%20Schedule%207.10.4i%20%28Eff.%201%20Jan%202025%29%201.pdf) | 1 Jan 2025 |
| `TQ_7103` | [Turquoise Tariff Schedule v7.10.3](https://docs.londonstockexchange.com/sites/default/files/documents/turquoise-tariff-schedule-7-10-3-eff-01-apr-2024.pdf.pdf) | 1 Apr 2024 |
| `TQE_24` | [Turquoise Europe Tariff Schedule v2.4](https://docs.londonstockexchange.com/sites/default/files/documents/turquoise-europe-tariff-schedule-2-4-eff-01-apr-2024.pdf.pdf) | 1 Apr 2024 |
| `AQUIS_20260101` | [Aquis Exchange Fee Schedule v2](https://aqx-web-prod-s3-public-read.s3.eu-west-2.amazonaws.com/Aquis_Fee_Schedule_effective_1_January_2026_v2_Nov25_update_2100a5c9f4.pdf) | 1 Jan 2026 |
| `EQD_20260401` | [Equiduct Fee Schedule](https://www.equiduct.com/wp-content/uploads/2025/06/Fee-Schedule.pdf) | 1 Apr 2026 |
