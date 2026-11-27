# European Cash Equity Exchange & MTF Fee Specification (KDB+/Q Implementation Guide)

## 1. Purpose & Architectural Overview

This specification defines the reference fee schedules, input execution data schema, and multi-pass calculation logic required to compute explicit exchange and MTF execution fees across European cash equity venues in **kdb+/q**.

### Core Design Principles
1. **Segment MIC Routing Key:** Fills must be joined on the **Segment MIC** (FIX Tag 30 `LastMkt`), not the Operating MIC, because multi-book venues apply distinct tariffs across Lit CLOB, Dark Midpoint (RPW), Periodic Auctions, Large-in-Scale (LIS), and Post-Close/Trade-at-Last (TAL) books.
2. **Three-Pass Aggregation:** Exchange fees cannot be calculated purely row-by-row at the child-fill level. The kdb+/q pipeline must execute in three passes:
   * **Pass 1 (Monthly / Member-Group Level):** Resolve volume-tiered ad valorem rates, LP passive market-share rebates, and message-based subscription unit costs by `(operating_mic, account_capacity, month)`.
   * **Pass 2 (Child-Fill Level):** Compute base ad valorem bps fees plus fill-level surcharges (e.g., LSE hidden/iceberg surcharge, Aquis OptimX liquidity surcharge) in the venue's billing currency.
   * **Pass 3 (Order / Day / Trade Level):** Apply per-order ticket fees once per `(parent_order_id, execution_mic, trade_date)` (Euronext), enforce daily per-order minimum fee floors (LSE), enforce per-trade min/max caps (SIX, Wiener Börse), and optionally prorate order-level adjustments back down to child fills by notional weight.
3. **Currency & Sub-Unit Normalization:** UK equities frequently report execution prices in **pence (`GBX` / `GBp`)** while LSE and UK MTFs bill in **pounds (`GBP`)**. All `GBX`/`GBp` notionals must be divided by $100$ before applying bps rates or comparing against `GBP` minimum floors (e.g., `£0.11`).

---

## 2. Input Execution Table Schema (`executions`)

The downstream kdb+/q agent should expect an input table named `executions` (or normalize raw FIX/OMS logs into this schema) with the following columns:

| Column Name | KDB+ Type | FIX Tag | Granularity | Allowed Values / Description |
| :--- | :--- | :--- | :--- | :--- |
| `trade_date` | `date` (`d`) | Tag 75 | Fill | Trading date (`YYYY.MM.DD`). Used for daily order floors and monthly tier grouping. |
| `exec_time` | `timestamp` (`p`) | Tag 60 | Fill | Execution timestamp (UTC). |
| `fill_id` | `symbol` (`s`) | Tag 17 | Fill | Unique execution/fill identifier (`ExecID`). |
| `parent_order_id` | `symbol` (`s`) | Tag 11 / 41 | Order | Root parent/slice order ID sent to the venue. Critical for grouping partial fills for per-order ticket fees and daily order minimum floors. |
| `execution_mic` | `symbol` (`s`) | Tag 30 | Fill | ISO 10383 **Segment MIC** where the fill occurred (e.g., `` `XLON ``, `` `XPAR ``, `` `BATE ``, `` `BATD ``, `` `AQXD ``). |
| `operating_mic` | `symbol` (`s`) | Derived | Fill | ISO 10383 **Operating MIC** used to aggregate monthly volume tiers across sibling books (e.g., `` `XLON ``, `` `XPAR ``, `` `BCXE ``, `` `CCXE ``, `` `TRQX ``, `` `TQEX ``, `` `AQXE ``, `` `AQEU ``). |
| `primary_listing_mic` | `symbol` (`s`) | Ref Data | Instrument | Home primary market MIC of the security (e.g., `` `XPAR ``, `` `XMAD ``). Required for Euronext Option 2 blue-chip classification and Equiduct Spain OC/CC surcharges. |
| `is_blue_chip` | `boolean` (`b`) | Ref Data | Instrument | `1b` if constituent of eligible primary blue-chip index (CAC 40, AEX 25, BEL 20, PSI 20, SBF 120, AMX, ISEQ 20, OBX 25, FTSE MIB, FTSE 100, SMI/SLI), else `0b`. |
| `executed_qty` | `float` (`f`) | Tag 32 | Fill | Executed share quantity (`LastQty`). |
| `exec_price` | `float` (`f`) | Tag 31 | Fill | Executed price in `trade_ccy` (`LastPx`). |
| `trade_ccy` | `symbol` (`s`) | Tag 15 | Fill | Trade price currency (e.g., `` `GBX ``, `` `GBP ``, `` `EUR ``, `` `CHF ``, `` `SEK ``, `` `DKK ``, `` `NOK ``). |
| `billing_ccy` | `symbol` (`s`) | Derived | Venue | Venue invoice currency (`` `GBP `` for UK venues, `` `EUR `` for Eurozone/EU MTFs, `` `CHF `` for SIX, local Nordic ccy for Nasdaq Nordic). |
| `fx_to_billing_ccy` | `float` (`f`) | Ref Data | Fill | Spot FX multiplier converting major `trade_ccy` into `billing_ccy` (`1.0` when `trade_ccy` equals `billing_ccy`, or `0.01` when `trade_ccy` is `` `GBX `` and `billing_ccy` is `` `GBP ``). |
| `liquidity_ind` | `symbol` (`s`) | Tag 851 | Fill | Execution liquidity role: `` `MAKER `` (Added/Passive), `` `TAKER `` (Removed/Aggressive), `` `AUCTION `` (Uncross/Batch), or `` `UNKNOWN ``. |
| `session_type` | `symbol` (`s`) | Tag 625 | Fill | Matching mechanism/session: `` `CONTINUOUS ``, `` `OPEN_AUCTION ``, `` `CLOSE_AUCTION ``, `` `PERIODIC_AUCTION ``, `` `DARK_RPW ``, `` `LIS_BLOCK ``, `` `POST_CLOSE_TAL ``, or `` `RFQ ``. |
| `display_type` | `symbol` (`s`) | Tag 18 / 1138 | Order/Fill | Order visibility: `` `LIT ``, `` `HIDDEN ``, or `` `ICEBERG_HIDDEN `` (non-displayed reserve refill portion). |
| `order_tif` | `symbol` (`s`) | Tag 59 / 40 | Order | Order type / Time-in-Force: `` `DAY ``, `` `IOC ``, `` `FOK ``, `` `STOP ``, `` `PEGGED ``. |
| `account_capacity` | `symbol` (`s`) | Tag 528 / 1 | Order | Member tariff bucket: `` `AGENCY `` (Standard Client/House), `` `LP `` (Registered Liquidity Provider / Market Maker), `` `RMO `` (Retail Member Organization), `` `OMEGA `` (Euronext Omega), or `` `RETAIL_APEX `` (Equiduct Apex). |
| `special_match_flag` | `symbol` (`s`) | Venue Tag | Fill | Venue-specific execution sub-tag: `` `NONE ``, `` `OPTIMX `` (Aquis AMP vs. OptimX liquidity), `` `SWEEP `` (Xetra Midpoint Sweep), or `` `TCS_CROSS `` (Euronext Guaranteed Principal Cross). |
| `msg_count` | `long` (`j`) | OMS Log | Order | Number of chargeable order messages generated by `parent_order_id` (used for Aquis message-based tariffs and Euronext OTR tracking). |

---

## 3. European Venue Fee Schedule by ISO 10383 Segment MIC

### 3.1 Primary Regulated Markets & Domestic MTFs

| Segment MIC | Operating MIC | Venue & Book | Session Types | Billing Ccy | Base Tariff & Tier Rules | Floors, Caps & Surcharges |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `XLON` | `XLON` | London Stock Exchange (Main Market / SETS) | `CONTINUOUS`, `OPEN_AUCTION`, `CLOSE_AUCTION`, `POST_CLOSE_TAL`, `RFQ` | `GBP` | **Marginal Monthly Value Tiers (Equities):**<br>- $\le$ £3.5bn: **0.45 bps**<br>- £3.5bn–£8.5bn: **0.35 bps**<br>- $>$ £8.5bn: **0.25 bps**<br>**FTSE 100 LP Scheme** ($\ge 3\%$ passive share): **-0.15 bps** passive rebate.<br>**RFQ:** **0.30 bps** (Requester) / **0.10 bps** (Respondent). | **£0.11** (11p) min per executed `parent_order_id` per `trade_date`.<br>**+0.25 bps** surcharge on `HIDDEN` / `ICEBERG_HIDDEN` fills. |
| `AIMX` | `XLON` | LSE — AIM MTF | `CONTINUOUS`, `OPEN_AUCTION`, `CLOSE_AUCTION` | `GBP` | Shares `XLON` monthly equity value tiers (**0.45 / 0.35 / 0.25 bps**). | **£0.11** (11p) min per executed `parent_order_id` per `trade_date`; **+0.25 bps** hidden/iceberg surcharge. |
| `XLOM` | `XLON` | LSE — Non-AIM MTF | `CONTINUOUS`, `RFQ` | `GBP` | Configurable `BILATERAL_TIER` per *LSE Trading Services Price List*. | Governed by LSE non-AIM MTF tariff. |
| `XLOX` | `XLON` | LSE — RPW System | `DARK_RPW` | `GBP` | Symmetric midpoint ad valorem rate per *LSE Trading Services Price List*. | Configurable `BILATERAL_TIER`. |
| `XPAR`, `XAMS`, `XBRU`, `XLIS`, `XMSM`, `XDUB`, `XOSL` | `XPAR` (or local OpMIC) | Euronext Cash Markets (Paris, Amsterdam, Brussels, Lisbon, Dublin, Oslo) | `CONTINUOUS`, `OPEN_AUCTION`, `CLOSE_AUCTION`, `POST_CLOSE_TAL` | `EUR` | **Option 1 (Marginal Monthly Tiers):**<br>- $\le$ €0.7bn: **0.95 bps**<br>- €0.7bn–€2.0bn: **0.70 bps**<br>- €2.0bn–€3.5bn: **0.63 bps**<br>- €3.5bn–€28.0bn: **0.55 bps**<br>- $>$ €28.0bn: **0.45 bps**<br>**Option 2-A (€250k/mo min):** **0.10 bps** (blue-chip) / **0.60 bps** (other).<br>**Option 2-B (No min):** **0.15 bps** (blue-chip) / **0.80 bps** (other).<br>**LP Rebates:** **-0.20 to -0.25 bps** passive / **0.25 bps** aggressive.<br>**RMO:** **0.95 bps** ($\le$ €0.5bn) down to **0.55 bps** ($>$ €1.5bn). | **Option 1 ticket fee:** **+€0.15** per executed `parent_order_id`.<br>**Option 2-A ticket fee:** **+€0.60** (blue-chip) / **+€1.00** (other) per order.<br>**Option 2-B ticket fee:** **+€1.00** (blue-chip) / **+€1.30** (other) per order.<br>**RMO ticket fee:** **€0.00** (optional €200k/mo cap subject to 0.55 bps floor).<br>**Ancillary:** **+€0.02** per executed `IOC`/`FOK`; **+€0.30** per `STOP` order; **+€0.10** per excess order above **100:1** daily OTR. |
| `MTAA` | `XMIL` / `MTAA` | Euronext Milan (Borsa Italiana Main Market) | `CONTINUOUS`, `OPEN_AUCTION`, `CLOSE_AUCTION`, `POST_CLOSE_TAL` | `EUR` | Aligns with Euronext Cash Markets ad valorem tiers (**0.95–0.45 bps** under Option 1, effective Nov 2026). | **€0.00** per-order ticket fee (explicitly waived on `MTAA`, `EXGM`, and `MIVX`). |
| `ALXP`, `ALXB`, `ALXL`, `EXGM`, `MERK`, `XOAS`, `MIVX` | `XPAR` / local | Euronext Growth, Euronext Expand & MIV | `CONTINUOUS`, `OPEN_AUCTION`, `CLOSE_AUCTION` | `EUR` | Euronext non-blue-chip / Growth ad valorem schedule. | Ticket fee **+€0.15** on `ALXP`/`ALXB`/`ALXL`/`MERK`/`XOAS`; **€0.00** on `EXGM` and `MIVX`. Subject to 100:1 OTR surcharge. |
| `XETA` (`XETR`) | `XETR` / `XFRA` | Deutsche Börse Xetra — Regulierter Markt | `CONTINUOUS`, `OPEN_AUCTION`, `CLOSE_AUCTION`, `DARK_RPW`, `POST_CLOSE_TAL` | `EUR` | **Xetra Midpoint (`DARK_RPW`):** **0.30 bps** flat (`SPECIAL_MATCH_FLAG != SWEEP`); Midpoint `SWEEP` billed at member CLOB rate.<br>**CLOB & Auctions:** Configurable `BILATERAL_TIER` (*FWB Price List* monthly volume tiers + HFT/LP rebates). | Per-trade min/max caps per *FWB Price List*. |
| `XETB`, `XETS` | `XETR` / `XFRA` | Deutsche Börse Xetra — Freiverkehr & Scale | `CONTINUOUS`, `OPEN_AUCTION`, `CLOSE_AUCTION` | `EUR` | Configurable `BILATERAL_TIER` (*FWB Price List*). | Per-trade min/max caps per *FWB Price List*. |
| `XSWX` | `XSWX` | SIX Swiss Exchange (Blue Chips & Mid/Small Cap) | `CONTINUOUS`, `OPEN_AUCTION`, `CLOSE_AUCTION`, `POST_CLOSE_TAL`, `RFQ` | `CHF` | **Standard Scale:** **1.50 bps** ad valorem (volume-discounted blue-chip tiers available under *List of Charges under the Trading Rules*).<br>**Quote on Demand (`RFQ`):** **CHF 1.50** flat per trade. | **CHF 1.00** min floor and **CHF 100.00** max cap per trade.<br>**CHF 0.00** surcharge for `POST_CLOSE_TAL`. |
| `XSWM` | `XSWX` | SIX Swiss Exchange — SwissAtMid | `DARK_RPW`, `LIS_BLOCK` | `CHF` | Inherits member's standard `XSWX` order book rate with **0.00 bps** additional midpoint/block surcharge. | Inherits **CHF 1.00** min floor / **CHF 100.00** max cap per trade. |
| `XSTO`, `XHEL`, `XCSE` | `XSTO` / `XHEL` / `XCSE` | Nasdaq Nordic (Stockholm, Helsinki, Copenhagen) | `CONTINUOUS`, `OPEN_AUCTION`, `CLOSE_AUCTION`, `DARK_RPW`, `PERIODIC_AUCTION` | `SEK` / `EUR` / `DKK` | Configurable `BILATERAL_TIER` (*INET Nordic Fee List*): separate rate lines for Lit CLOB, *Nordic@Mid* (`DARK_RPW`), and *Auction on Demand* (`PERIODIC_AUCTION`). | Volume-tiered symmetric bps + Market Maker/LP rebates. |
| `XMAD` | `BMEX` | Bolsa de Madrid / BME SIBE | `CONTINUOUS`, `OPEN_AUCTION`, `CLOSE_AUCTION` | `EUR` | Configurable `BILATERAL_TIER` (*BME Trading Fee Schedule*). | Tiered ad valorem + per-order schedule. |
| `WBAH` | `XWBO` | Wiener Börse — Official Market | `CONTINUOUS`, `OPEN_AUCTION`, `CLOSE_AUCTION` | `EUR` | Standard **0.70 bps / 0.25 bps** scale (*Schedule of Fees of Wiener Börse AG*). | Per-trade min and max caps per *Wiener Börse Schedule of Fees*. |

---

### 3.2 Pan-European MTFs (Lit, Dark, Periodic Auctions & LIS)

| Segment MIC | Operating MIC | Venue & Book | Session Types | Billing Ccy | Base Tariff & Tier Rules | Floors, Caps & Surcharges |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `BATE` | `BCXE` | Cboe UK Equities — BXE Lit | `CONTINUOUS`, `CLOSE_AUCTION` | `GBP` | Asymmetric `MAKER` rebate / `TAKER` fee (`BILATERAL_TIER` per *Cboe UK Price List*). | Liquidity-band / ADV tier modifiers. |
| `BATD` | `BCXE` | Cboe UK Equities — BXE Dark | `DARK_RPW` | `GBP` | Symmetric ad valorem bps (`BILATERAL_TIER` per *Cboe UK Price List*). | Zero maker/taker asymmetry. |
| `BATP` | `BCXE` | Cboe UK Equities — BXE Periodic Auctions | `PERIODIC_AUCTION` | `GBP` | Symmetric ad valorem bps (**0.30 bps** reference rate per Cboe fee notices; configurable `BILATERAL_TIER`). | Batch auction uncross pricing. |
| `CHIX` | `BCXE` | Cboe UK Equities — CXE Lit | `CONTINUOUS`, `CLOSE_AUCTION` | `GBP` | Asymmetric `MAKER` rebate / `TAKER` fee (`BILATERAL_TIER` per *Cboe UK Price List*). | Separate rebate/take table from `BATE`. |
| `CHID` | `BCXE` | Cboe UK Equities — CXE Dark | `DARK_RPW` | `GBP` | Symmetric ad valorem bps (`BILATERAL_TIER` per *Cboe UK Price List*). | Zero maker/taker asymmetry. |
| `LISX`, `XWAP` | `BCXE` | Cboe UK — BIDS LIS & VWAP-X | `LIS_BLOCK`, `PERIODIC_AUCTION` | `GBP` | Symmetric ad valorem bps (`BILATERAL_TIER` per *Cboe UK Price List*). | LIS orders require ESMA/FCA LIS size eligibility. |
| `CEUX` | `CCXE` | Cboe NL Equities — DXE Lit | `CONTINUOUS`, `CLOSE_AUCTION` | `EUR` | Asymmetric `MAKER` rebate / `TAKER` fee (`BILATERAL_TIER` per *Cboe NL Price List*). | EU-27 / EEA order book. |
| `CEUD` | `CCXE` | Cboe NL Equities — DXE Dark | `DARK_RPW` | `EUR` | Symmetric ad valorem bps (`BILATERAL_TIER` per *Cboe NL Price List*). | Zero maker/taker asymmetry. |
| `BEUP` | `CCXE` | Cboe NL Equities — DXE Periodic Auctions | `PERIODIC_AUCTION` | `EUR` | Symmetric ad valorem bps (mirrors `BATP` schedule; configurable `BILATERAL_TIER`). | EU-27 batch auctions. |
| `LISZ` | `CCXE` | Cboe NL Equities — BIDS LIS EU | `LIS_BLOCK` | `EUR` | Symmetric ad valorem bps (`BILATERAL_TIER` per *Cboe NL Price List*). | ESMA LIS threshold required. |
| `TRQX`, `TQEX` | `TRQX` / `TQEX` | LSEG Turquoise UK (`TRQX`) & Europe (`TQEX`) Lit | `CONTINUOUS` | `GBP` / `EUR` | Asymmetric `MAKER` rebate / `TAKER` fee aggregated by member group (`BILATERAL_TIER` per *Turquoise Tariff Schedule v3.1*, eff. 01 Sep 2026). | Separate UK (`GBP`) and EU (`EUR`) member volume aggregation. |
| `TRQM`, `TQEM` | `TRQX` / `TQEX` | Turquoise Plato Dark UK (`TRQM`) & EU (`TQEM`) | `DARK_RPW`, `LIS_BLOCK` | `GBP` / `EUR` | Symmetric ad valorem bps (`BILATERAL_TIER` per *Turquoise Tariff Schedule v3.1*): separate rate bands for Midpoint (`DARK_RPW`) vs. Block Discovery (`LIS_BLOCK`). | Zero maker/taker asymmetry. |
| `TRQA`, `TQEA` | `TRQX` / `TQEX` | Turquoise Plato Lit Auctions UK (`TRQA`) & EU (`TQEA`) | `PERIODIC_AUCTION` | `GBP` / `EUR` | Symmetric ad valorem bps (`BILATERAL_TIER` per *Turquoise Tariff Schedule v3.1*). | Optional Member Priority Matching modifier. |
| `AQXE`, `AQEU` | `AQXE` / `AQEU` | Aquis Exchange UK (`AQXE`) & EU (`AQEU`) Lit & MaC | `CONTINUOUS`, `POST_CLOSE_TAL` | `GBP` / `EUR` | **`MAKER` (`CONTINUOUS`) & `POST_CLOSE_TAL`:** **0.00 bps** (free).<br>**`TAKER` (`CONTINUOUS`):**<br>- *Subscription:* Amortized monthly message tier.<br>- *Pay-as-You-Go:* **£0.15** (15p) per chargeable message (subject to £2,500/mo min).<br>- *LP Tiers:* **0.35 bps** down to **0.125 bps** ($\ge 12.5\%$ passive share). | `POST_CLOSE_TAL` (Market at Close) carries a fixed monthly subscription fee (0.00 bps variable). |
| `AQXD`, `AQED` | `AQXE` / `AQEU` | Aquis Matching Pool (AMP) & VWAP Match | `DARK_RPW`, `PERIODIC_AUCTION` | `GBP` / `EUR` | **AMP Standard (`special_match_flag == NONE`):** **0.20 bps** flat.<br>**AMP vs. OptimX (`special_match_flag == OPTIMX`):** **1.30 bps** flat.<br>**Aquis VWAP Match (`AVM`):** **0.20 bps** flat. | Billed on notional bps independently of Lit message tiers. |
| `AQXA`, `AQEA` | `AQXE` / `AQEU` | Aquis Auction on Demand (AoD) UK & EU | `PERIODIC_AUCTION` | `GBP` / `EUR` | **1 chargeable message** per executing `parent_order_id` (or **£0.15** Pay-as-You-Go); **0.00 bps** for registered LPs in assigned stocks. | Multiple partial fills on the same AoD `parent_order_id` count as **1** message total. |
| `EQTB` | `XBER` | Equiduct (Börse Berlin — Apex & Zenith) | `CONTINUOUS`, `OPEN_AUCTION`, `CLOSE_AUCTION` | `EUR` | **`RETAIL_APEX` (`CONTINUOUS` VBBO):** **0.00 bps**.<br>**`RETAIL_APEX` (`OPEN_AUCTION` / `CLOSE_AUCTION`):** Mirrors primary listing venue fee; if `primary_listing_mic == XMAD` (Spain), **0.30 bps** (or **1.00 bp**) + **€1.00** per order.<br>**`AGENCY` / Zenith (`CONTINUOUS`):** **0.30 bps** stepping down to **0.05 bps** ($>$ €20m); Select LP rebate **-0.12 bps**. | Technical internalisation capped at **€200,000/yr** (or **€100,000** upfront) up to €500m/day. |
| `SGMX`, `SGMU`, `UBSY`, `XUBS`, `XPOS`, `XPAC`, `LIQU`, `LIQH` | Broker MTF | Institutional Dark / Block MTFs (Sigma X, UBS MTF, POSIT, Liquidnet) | `DARK_RPW`, `LIS_BLOCK` | `GBP` / `EUR` | Symmetric ad valorem bps (`BILATERAL_TIER` per broker MTF rate card). | Zero maker/taker asymmetry. |

---

## 4. Configurable Member Parameter Table (`member_tiers`)

Because Cboe (`BATE`, `CHIX`, `CEUX`), Turquoise (`TRQX`, `TQEX`), Xetra (`XETA`), Nasdaq Nordic (`XSTO`, `XHEL`, `XCSE`), and BME (`XMAD`) assign volume-tier bps based on a firm's monthly market share or bilateral membership election, the kdb+/q system should read from a configurable parameter table `member_tiers`:

```q
/ Expected structure for member-specific bilateral / election parameters
member_tiers: ([operating_mic:`symbol$(); segment_mic:`symbol$(); session_type:`symbol$(); account_capacity:`symbol$()]
    pricing_mode: `symbol$();      / `TIERED_MARGINAL | `FLAT_BPS | `MSG_SUBSCRIPTION | `MSG_PAYG | `EURONEXT_OPT1 | `EURONEXT_OPT2A | `EURONEXT_OPT2B | `EURONEXT_OMEGA
    maker_bps: `float$();          / Negative value = rebate (e.g., -0.15), Positive = fee
    taker_bps: `float$();          / Positive value = fee (e.g., 0.30)
    auction_bps: `float$();        / Symmetric auction / TAL rate
    dark_bps: `float$();           / Symmetric dark / LIS rate
    hidden_surcharge_bps: `float$();
    per_order_fee: `float$();      / Added once per (parent_order_id, execution_mic, trade_date)
    daily_order_min: `float$();    / Floor applied to sum of fill fees per (parent_order_id, execution_mic, trade_date)
    per_trade_min: `float$();      / Floor applied per individual fill (e.g., SIX CHF 1.00)
    per_trade_max: `float$();      / Cap applied per individual fill (e.g., SIX CHF 100.00)
    monthly_fixed_fee: `float$();  / Fixed monthly subscription / MaC fee for amortization
    msg_unit_fee: `float$()        / Cost per chargeable message (e.g., 0.15 GBP for Aquis PAYG)
 );
```

### Marginal Volume Tier Lookup Table (`volume_tiers`)
For venues using **marginal** (progressive bracket) monthly tiers (e.g., LSE `XLON`, Euronext `XPAR`/`XAMS`/`XBRU`/`XLIS`/`XOSL`/`MTAA`), compute the effective blended bps rate for the month by running total monthly `billing_notional` through marginal brackets:

| Operating MIC | Account Capacity | Bracket Lower Bound (Billing Ccy) | Bracket Upper Bound (Billing Ccy) | Marginal Rate (bps) |
| :--- | :--- | :--- | :--- | :--- |
| `XLON` | `AGENCY` | `0.0` | `3500000000.0` | `0.45` |
| `XLON` | `AGENCY` | `3500000000.0` | `8500000000.0` | `0.35` |
| `XLON` | `AGENCY` | `8500000000.0` | `0w` | `0.25` |
| `XPAR` (Euronext Group) | `AGENCY` (Opt 1) | `0.0` | `700000000.0` | `0.95` |
| `XPAR` (Euronext Group) | `AGENCY` (Opt 1) | `700000000.0` | `2000000000.0` | `0.70` |
| `XPAR` (Euronext Group) | `AGENCY` (Opt 1) | `2000000000.0` | `3500000000.0` | `0.63` |
| `XPAR` (Euronext Group) | `AGENCY` (Opt 1) | `3500000000.0` | `28000000000.0` | `0.55` |
| `XPAR` (Euronext Group) | `AGENCY` (Opt 1) | `28000000000.0` | `0w` | `0.45` |
| `XPAR` (Euronext Group) | `RMO` | `0.0` | `500000000.0` | `0.95` |
| `XPAR` (Euronext Group) | `RMO` | `500000000.0` | `1500000000.0` | `0.75` |
| `XPAR` (Euronext Group) | `RMO` | `1500000000.0` | `0w` | `0.55` |

---

## 5. Step-by-Step KDB+/Q Calculation Pipeline

The kdb+/q agent must implement the following deterministic calculation sequence:

### Step 0: Notional Normalization
Compute `billing_notional` for each row in `executions`:
$$\text{billing\_notional} = \text{executed\_qty} \times \text{exec\_price} \times \text{fx\_to\_billing\_ccy}$$
* **Critical Guardrail:** If `trade_ccy in `GBX`GBp` and `billing_ccy = `GBP`, ensure `fx_to_billing_ccy = 0.01` so that prices quoted in pence are converted to pounds before applying bps or floors.

### Pass 1: Monthly Tier & Subscription Resolution
1. Extract `month: `month$trade_date`.
2. **Marginal Ad Valorem Venues (`XLON`, Euronext `Opt 1`, Euronext `RMO`):**
   * Aggregate eligible monthly `billing_notional` by `(operating_mic, account_capacity, month)`.
   * Apply the progressive bracket formula for total monthly volume $V$:
     $$\text{Total Monthly Ad Valorem Fee} = \sum_{i} \max\left(0,\; \min(V, U_i) - L_i\right) \times r_i \times 10^{-4}$$
   * Compute the effective marginal-blended bps rate for that month:
     $$r_{\text{eff}} = \frac{\text{Total Monthly Ad Valorem Fee}}{V} \times 10^{4}$$
3. **Aquis Message Subscription (`AQXE`, `AQEU` when `pricing_mode = `MSG_SUBSCRIPTION`):**
   * Count total chargeable messages across the month:
     * Each executing `TAKER` `parent_order_id` in `CONTINUOUS` counts as `msg_count` messages.
     * Each executing `parent_order_id` in `PERIODIC_AUCTION` (`AQXA`, `AQEA`) counts as **1** chargeable message regardless of partial fill count.
   * Derive realized unit message cost: `msg_unit_fee = monthly_fixed_fee % total_monthly_chargeable_msgs`.

### Pass 2: Child-Fill Base Fee & Surcharges
For every child fill in `executions`, calculate `fill_base_fee` (in `billing_ccy`):

1. **Select Base Rate $r_{\text{base}}$ (in bps):**
   * If `session_type = `CONTINUOUS`: use `maker_bps` if `liquidity_ind = `MAKER`, else `taker_bps` (substituting $r_{\text{eff}}$ from Pass 1 for tiered symmetric primary markets).
   * If `session_type in `OPEN_AUCTION`CLOSE_AUCTION`PERIODIC_AUCTION`POST_CLOSE_TAL`: use `auction_bps` (or $r_{\text{eff}}$ on primary markets).
   * If `session_type in `DARK_RPW`LIS_BLOCK`: use `dark_bps`.
2. **Apply Venue-Specific Fill Overrides:**
   * **Aquis AMP (`AQXD`, `AQED`):** If `special_match_flag = `OPTIMX`, override $r_{\text{base}} = 1.30\text{ bps}$ (vs. $0.20\text{ bps}$ standard).
   * **Xetra Midpoint (`XETA` with `session_type = `DARK_RPW`):** If `special_match_flag = `SWEEP`, override $r_{\text{base}}$ with the member's `XETA` `CONTINUOUS` rate; otherwise $r_{\text{base}} = 0.30\text{ bps}$.
   * **Euronext Guaranteed Principal Cross (`special_match_flag = `TCS_CROSS`):** Set $r_{\text{base}} = 0.05\text{ bps}$, capped at `45.0` EUR per fill.
   * **Equiduct Apex (`EQTB` with `account_capacity = `RETAIL_APEX`):** Set $r_{\text{base}} = 0.00\text{ bps}$ in `CONTINUOUS`. In `OPEN_AUCTION` / `CLOSE_AUCTION`, inherit the primary listing venue's fee (or `0.30 bps` + `1.00 EUR` per order if `primary_listing_mic = `XMAD`).
3. **Apply Fill-Level Surcharges $r_{\text{surcharge}}$:**
   * **LSE Hidden/Iceberg (`execution_mic in `XLON`AIMX` and `display_type in `HIDDEN`ICEBERG_HIDDEN`):** Add $+0.25\text{ bps}$.
4. **Compute Raw Fill Fee:**
   $$\text{fill\_raw\_fee} = \text{billing\_notional} \times \left(r_{\text{base}} + r_{\text{surcharge}}\right) \times 10^{-4}$$
5. **Apply Per-Trade Min/Max Caps (where applicable, e.g., `XSWX`, `XSWM`, `WBAH`):**
   $$\text{fill\_capped\_fee} = \text{per\_trade\_max} \;\wedge\; \left(\text{per\_trade\_min} \;\vee\; \text{fill\_raw\_fee}\right)$$
   *(Note: In kdb+/q, `|` is maximum and `&` is minimum, i.e., `per_trade_max & per_trade_min | fill_raw_fee`.)*

### Pass 3: Order-Level Ticket Fees, Daily Floors & Child Attribution
Group child fills by `(parent_order_id, execution_mic, trade_date)` to apply order-level mechanics without double-counting partial fills:

1. **Aggregate Raw Order Fee:**
   `order_fee_sum = sum fill_capped_fee`
2. **Add Per-Order Ticket & Ancillary Fees (Once per Order/Day):**
   * **Euronext Ticket Fee (`XPAR`, `XAMS`, `XBRU`, `XLIS`, `XOSL`, `ALXP`, `ALXB`, `ALXL`, `MERK`, `XOAS`):** Add `per_order_fee` (`0.15` EUR under Option 1; `0.60` or `1.00` EUR under Option 2-A). **Must be `0.0` EUR on `MTAA`, `EXGM`, `MIVX`, and `RMO` flow.**
   * **Euronext Ancillary Order Fees:** Add `0.02` EUR if `order_tif in `IOC`FOK`; add `0.30` EUR if `order_tif = `STOP`.
   * **Aquis Message Fee (`AQXE`, `AQEU`, `AQXA`, `AQEA`):** For chargeable `TAKER` / `PERIODIC_AUCTION` orders, add `chargeable_msgs * msg_unit_fee`.
3. **Enforce Daily Per-Order Minimum Floor (LSE `XLON`, `AIMX`):**
   $$\text{order\_final\_fee} = \text{daily\_order\_min} \;\vee\; \left(\text{order\_fee\_sum} + \text{order\_ticket\_fees}\right)$$
   *(For LSE `XLON`/`AIMX`, `daily_order_min = 0.11` GBP).*
4. **Prorate Order-Level Adjustments Back to Child Fills:**
   To maintain an exact reconciliation between child-fill sums and order-level invoices, distribute any order-level delta (`order_delta = order_final_fee - order_fee_sum`) across child fills proportionally to `billing_notional`:
   $$\text{fill\_final\_fee}_i = \text{fill\_capped\_fee}_i + \text{order\_delta} \times \frac{\text{billing\_notional}_i}{\sum_{j \in \text{order}} \text{billing\_notional}_j}$$
   *(Fallback if $\sum \text{billing\_notional}_j = 0$: divide equally by `count i`.)*

---

## 6. Edge Cases & Validation Rules for KDB+/Q Implementation

1. **Zero-Notional / Divide-by-Zero Guard:** Always guard divisions (`%` in q) when computing `r_eff`, `msg_unit_fee`, or notional proration weights (`$[0 = denom; 0f; num % denom]`).
2. **Negative Fees (Maker Rebates):** Passive fills on asymmetric MTFs (`BATE`, `CHIX`, `CEUX`, `TRQX`, `TQEX`) and Primary LP programs (`XLON` FTSE 100 LP, Euronext LP) produce **negative** `fill_final_fee` values representing rebates owed to the trading firm. Ensure minimum floors (`0.11` GBP on LSE) only apply to non-rebated tariff schedules or after checking LP rebate eligibility.
3. **Euronext Order-to-Trade Ratio (OTR) Penalty:** Track daily order-to-trade ratio at the member level across `XPAR`, `XAMS`, `XBRU`, `XLIS`, `XOSL`, `MTAA`, `ALXP`, `ALXB`, `ALXL`, `EXGM`, `MERK`, `XOAS`, `MIVX`. If `total_orders > 100 * total_trades` on a given `trade_date`, assess `0.10` EUR per excess order (`(total_orders - 100 * total_trades) * 0.10`).
4. **Multi-Day Good-Til-Cancel (GTC) Orders:** Grouping floors by `(parent_order_id, execution_mic, trade_date)` ensures a GTC order filled across two separate dates correctly incurs LSE's 11p daily minimum floor on each active execution date.

---

## 7. Official Exchange & MTF Tariff Sources

* **London Stock Exchange (LSE):** *Trading Services Price List* & *Off-Book Trade Reporting & MIC Guide* (`londonstockexchange.com` / `lseg.com`)
* **Euronext:** *Euronext Cash Markets Trading Fee Guide (Effective 01 SEP 2026 & 01 NOV 2026)*, *Market Maker & Liquidity Provider Trading Fee Guide (Effective 01 JUL 2026 & 16 NOV 2026)*, & *OTR Calculation and Reporting Service v7.0* (`euronext.com`)
* **Deutsche Börse Xetra:** *Price List for the Utilization of the Trading Systems of Frankfurter Wertpapierbörse (FWB)* & *Xetra Midpoint Specification* (`cashmarket.deutsche-boerse.com`)
* **SIX Swiss Exchange:** *List of Charges under the Trading Rules* & *SIX Swiss Exchange Message no. 03/2026* (`six-group.com`)
* **Wiener Börse:** *Schedule of Fees of Wiener Börse AG* (`wienerborse.at`)
* **Nasdaq Nordic:** *INET Nordic Fee List* (`nasdaq.com`)
* **BME (Spanish Stock Exchange):** *BME Trading Fee Schedule* (`bolsasymercados.es`)
* **Cboe Europe Equities:** *Cboe UK & Cboe NL Equities Trading Price Lists & ISO SWIFT MIC Reference* (`cboe.com/europe/equities`)
* **LSEG Turquoise:** *Turquoise Europe Tariff Schedule (Version 3.1, Effective 01 SEP 2026)* & *Turquoise Trading Services Description v3.44.4* (`londonstockexchange.com`)
* **Aquis Exchange:** *Aquis Exchange Fee Schedule (Effective 01 JAN 2026)* (`aquis.eu`)
* **Equiduct:** *Equiduct Fee Schedule (Effective 01 APR 2026)* (`equiduct.com`)