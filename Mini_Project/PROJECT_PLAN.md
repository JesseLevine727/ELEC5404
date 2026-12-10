# ELEC 5404 Mini-Project: Project Plan

**Working title:** *Knowledge-based neural model of a GPDK045 StrongARM comparator for SAR ADC metastability analysis*

**Course:** ELEC 5404 / ELG 6344, Neural Networks for High-Speed/High-Frequency Circuit Design (Prof. Q.J. Zhang)
**Student:** Jesse Levine
**Category:** 3, application of ANN to a practical example. The MLP-vs-KBNN study supplies the category-2 comparison.
**Due:** end of semester (date to confirm)
**Plan written:** 2026-10-29

---

## 1. Summary

A StrongARM latch is the comparator in most SAR ADCs. How long it takes to decide grows without bound as its input difference shrinks; that is metastability. An ADC's metastability error rate (about 10⁻⁶ to 10⁻⁹ per conversion) cannot be measured in transistor-level simulation, because it would take billions of comparisons.

This project builds fast neural models of a fresh GPDK045 StrongARM latch from Cadence Spectre data. The models predict the latch's **decision delay** and **energy per comparison** from its input difference and operating conditions. Two structures are compared:

- **MLP:** a pure black box.
- **KBNN:** a knowledge-based network with the regeneration law t_d = t₀ + τ·ln(1/ΔV_in) built in.

They are compared on accuracy, extrapolation into the metastable region, data efficiency, training cost and interpretability. The better model is then used to predict the metastability error rate of a 10-bit SAR ADC versus sampling rate, supply and temperature, and those predictions are checked against direct Spectre simulations.

---

## 2. Target SAR ADC and comparator specs (decided 2026-10-29)

**Target ADC:** 10-bit asynchronous SAR at **100 MS/s nominal**, GPDK045, VDD = 1.0 V. Top-plate sampling with a 2 Vpp differential full scale, so 1 LSB ≈ 1.95 mV.
**VCM-based switching**, so the comparator input common mode is fixed at **0.5 V**.
**Low-threshold (LVT) devices** throughout (`nmos1v_lvt` / `pmos1v_lvt`). Temperature range **0–85 °C**.

The first SVT build missed the speed specs badly: about 450 ps at 1 mV and τ ≈ 46 ps; with 4× devices still about 275 ps and 33 ps.
There are two separate limits:
- **Delay:** the input pair integrates slowly because VCM = 0.5 V is near the SVT threshold.
- **τ:** the cross-coupled latch sits at VDD/2 during regeneration, also near threshold.

Low-threshold devices throughout gave τ ≈ 14 ps at first-cut sizes. Changed to LVT on 2026-10-29.

| Comparator spec | Target | Reason |
|---|---|---|
| Decision time at ΔV_in ≈ ½ LSB (1 mV) | ≤ 100 ps (106 ps accepted, 2026-10-30) | per-bit cycle ≈ 800 ps; the comparator gets about 300 ps, the rest goes to logic and DAC settling |
| Regeneration time constant τ | ≤ ~15 ps | near metastability the latch sits at VDD/2; SVT is too close to threshold there (≈ 33–46 ps measured), LVT reaches ≈ 14 ps |
| Metastability rate at 100 MS/s | < 10⁻⁶ per conversion | follows from a ~300 ps budget and τ ≈ 15 ps (metastable below about 0.4 nV) |
| Input-referred noise | ≤ 0.65 mV rms (≈ LSB/3) | relaxed from 0.5 mV on 2026-10-30. Next to quantization noise it costs about 0.55 bit of ENOB (0.5 mV would cost 0.42). Reaching 0.5 mV would need extra X/Y capacitance, which slows exactly the delay and τ the models predict. |
| Offset (mismatch, Monte Carlo) | ≤ ~5 mV, 1σ | static offset only becomes ADC offset (calibratable); not modeled |
| Energy per comparison | ≤ ~50 fJ | about 11 decisions × 100 MS/s ≈ 50 µW |
| Output load | output inverters + ~5 fF per side | stands in for the SAR logic |
| Clock | 20 ps edges, reset while the clock is low | |

**Verified (final design, 2026-10-30, nominal 27 °C, 1.0 V, VCM 0.5 V):**
- t_d(1 mV) = 106 ps, 6 % over the ≤ 100 ps target. That target stood in for metastability, which is met with a wide margin: slack (300 ps − t_d)/τ = 19.5 → about 3×10⁻⁹ per conversion. Accepted on 2026-10-30; the design is frozen.
- τ = 10.0 ps, constant from 1 mV down to 1 nV
- E = 32 fJ
- offset σ = 2.23 mV (200-sample Monte Carlo)
- noise σ = 0.58 mV rms (transient noise)
- **Kickback:** with C_DAC = 300 fF per side the common-mode kick is −12 mV. The residual differential error at the next comparison is −0.04 % (0.8 ns reset) to −0.14 % (0.2 ns reset) of the input: a gain error, not an offset.
- **No decision memory** down to 1 µV with a 160 ps reset. This needed 1 µm reset switches (250 nm remembered decisions up to about 3 mV).

Noise meets the relaxed 0.65 mV spec. It missed the original 0.5 mV target, and widening the input pair or shrinking the tail did not change it.
Across the dataset range τ varies from 5.3 ps (VCM 0.6 V, 1.1 V, 0 °C) to 21.6 ps (VCM 0.4 V, 0.9 V, 85 °C); at VCM 0.5 V, from 5.9 to 18.6 ps.

The 100 MS/s choice comes from the metastability "cliff". Assuming 80 ps delay at 1 mV and τ = 15 ps, the rate is about 4×10⁻⁷ per conversion at 100 MS/s but about 10⁻² at 200 MS/s. The application (section 7) sweeps fs from 50 to 400 MS/s across that cliff.

---

## 3. Circuit (Cadence Virtuoso / Spectre, GPDK045)

- **Topology:** the modified StrongARM of Razavi, "The StrongARM Latch", IEEE SSC Magazine, Spring 2015, Fig. 1(b).
  - It precharges all four nodes (P, Q, X, Y); the original StrongARM (Fig. 1(a)) resets only X/Y, which costs gain and dynamic offset.
  - Razavi's lower-kickback alternative (Fig. 8(a), input pair clocked through the drain path instead of a tail) trades kickback for offset. It was not needed: the kickback here is small (section 2).
  - Clocked tail, input pair, cross-coupled NMOS and PMOS pairs.
  - Four reset PMOS switches, on the integration nodes and the outputs.
  - Output inverters driving a representative SAR-logic load.
- **Sizing (done 2026-10-29):** by simulation sweeps on the ADE netlist, then rebuilt and verified with the layout-aware geometry the PDK callbacks netlist (including LOD stress parameters). GPDK045 bin edges were checked first and are benign.
  - **Sizes (all L = 45 nm, LVT):**
    - input pair 12 µm (4 fingers)
    - tail 8 µm (4 fingers)
    - NMOS and PMOS latch 2 µm (2 fingers)
    - reset switches 1 µm (250 nm gave decision memory with a fast SAR reset)
    - output inverters 250 nm / 700 nm
  - **Details:** `cadence/latch/README.md`.
- **Testbench:**
  - ideal clock
  - differential input VCM ± ΔV_in/2
  - one comparison per simulation (fresh reset, so no memory between decisions). In a running SAR, later comparisons start from a partly recharged tail node and are about 1 % faster at 1 mV (latch README, kickback section); the dataset models the first-comparison delay.
- **Measured quantities:**
  - **t_d:** clock 50 % crossing to the winning output crossing VDD/2. The losing output stays below 0.25 V, so this is effectively the differential crossing.
  - **E:** VDD × supply charge over one full reset + evaluate cycle.
- **Spec verification** (not modeled): delay and τ, energy, noise (transient noise), offset (Monte Carlo), kickback onto a capacitive DAC, and decision memory are all done (2026-10-30).

---

## 4. What the models predict

| | Variable | Range | Sampling |
|---|---|---|---|
| **Inputs** | \|ΔV_in\| (differential input) | 1 µV – 300 mV | log-uniform |
| | VCM | 0.4 – 0.6 V (nominal 0.5 V) | uniform |
| | VDD | 0.9 – 1.1 V | uniform |
| | Temperature | 0 – 85 °C | uniform |
| **Outputs** | t_d, decision delay | ~tens – hundreds of ps | |
| | E, energy per comparison | ~tens of fJ | |

The nominal (no-mismatch) latch is symmetric, so the model uses |ΔV_in|. Both signs are simulated once as a symmetry check.

### Datasets

Generated 2026-10-30 by `cadence/latch/scripts/gen_dataset.py`; files and column definitions in `cadence/latch/data/dataset/` (README there).
Each sample is one Spectre transient of one comparison from reset, at the verification tolerances. A Verilog-A meter in series with the supply measures t_d and E inside the simulation (matches the waveform measurement to < 1 fs and 1 aJ).

| Set | ΔV_in range | Size | Sampling | Use |
|---|---|---|---|---|
| train | 100 µV – 300 mV | 2800 | scrambled Sobol, in order: any first N points are evenly spread | training; data-efficiency study takes the first N |
| val | 100 µV – 300 mV | 600 | independent uniform random | early stopping |
| test | 100 µV – 300 mV | 600 | independent uniform random | interpolation accuracy |
| extrap | 1 µV – 100 µV | 500 | uniform random | never trained on; tests the metastable region |
| slices | 1 µV – 300 mV, 6 per decade | 306 | 9 fixed (VCM, VDD, T): nominal, each input at both ends, worst and best corners | t_d vs ΔV_in curves; τ and t₀ fitted directly to Spectre |
| sym, tol | – | 50 + 50 | subsets of test/extrap | checks: −ΔV_in symmetry; half tolerances |
| Spot checks | specific points | ~20–50 | chosen later | application validation (section 7) |

**Training set: train only (2800 rows)** (decided 2026-10-30). Two more sets were simulated for `ann/exp_03_guard.py`:
- train_ext: the next 500 Sobol points, as a control.
- guard: 500 points in a band 10 % beyond the box.

A guard band halves the worst-case t_d error only if it extends ΔV_in past 0.3 V, and then it doubles to triples the worst-case E error. It is reported as an ablation, not used. Errors are reported by region (ΔV_in decade, distance from the box edge); see `ann/README.md`.

## 5. Models

Decisions of 2026-10-30 are marked (decided).

**Common to both:**
- **One network with both outputs** (t_d, E) for each model type (decided).
- **Input scaling:** log₁₀|ΔV_in|, VCM, VDD and T scaled to [−1, 1] with the training-set bounds. Extrapolation points then sit at −1 to −2.15 on the ΔV_in axis.
- **Loss:** relative MSE, mean over both outputs of ((ŷ − y)/y)² (decided). It matches the % error metric; t_d spans 36–285 ps, so plain MSE would mostly fit the slow points.
- **Activation: ReLU** in the MLP and in the KBNN sub-networks (decided), so the comparison isolates the built-in knowledge.

**MLP (black box)**
- Inputs (log₁₀|ΔV_in|, VCM, VDD, T) → outputs (t_d, E).
- **ReLU** hidden layers (decided). Default: one hidden layer, the course's **3-layer MLP** (input, hidden, output); a 4-layer MLP (two hidden layers) only if one layer plateaus. A tanh MLP (the textbook's classic form) is an optional control.
  - A ReLU network extrapolates linearly in its inputs, and t_d is linear in log₁₀|ΔV_in| below 1 mV. So the ReLU MLP may extrapolate better than a tanh one; the experiment will show.
- Hidden-layer size swept, e.g. 10, 20, 40, 80 neurons (more if ReLU needs it), to address "how many hidden neurons" and to compare against the KBNN at similar parameter counts.

**KBNN (knowledge-based)**

    t_d = t₀(z) + τ(z)·L + [g(|ΔV_in|, z) − g(0, z)]
    E   = E₀(z) + s(z)·L + [q(|ΔV_in|, z) − q(0, z)]        z = (VCM, VDD, T),  L = ln(1 mV / |ΔV_in|)

- **Evidence for this form** (dataset slices, fitted on 1–100 µV):
  - t_d follows the log law to within 0.1–0.8 ps up to 1 mV at every condition.
  - E also follows a log law below 100 µV, to within 0.004 fJ, with slope s = 0.54–0.95 fJ per neper. s/τ = 28–163 µW, the extra power drawn while metastable.
  - Above a few mV both depart from the law. At 300 mV, t_d is off by −75 ps (VCM 0.4 V) to +21 ps (VDD 0.9 V). The departure grows from zero roughly in proportion to ΔV_in, not log ΔV_in.
- **One model, both outputs:** two ReLU sub-networks feed a formula layer with no weights (the two equations above). It is trained as one network with one loss.
  - **Layers** (course convention, input layer counted): 4.
    1. Input: z and |ΔV_in|; L is computed from ΔV_in.
    2. One ReLU hidden layer, in two parallel blocks: the parameter block sees z only; the correction block sees |ΔV_in| and z.
    3. Linear layer giving t₀, τ, E₀, s, g and q (softplus on τ and s).
    4. Knowledge/output layer: the fixed formulas.
  - It has the same single hidden layer as the 3-layer MLP; the difference is layers 3–4, where the knowledge sits. If the MLP moves to two hidden layers, so do both KBNN blocks (5 layers).
  - The split into two sub-networks is required, not a choice. t₀, τ, E₀ and s must not see ΔV_in, or the log-law slope could change with ΔV_in and extrapolation would no longer be guaranteed. The correction must see ΔV_in, but on a linear scale and zeroed at ΔV_in = 0.
- **Parameter network:** a network of z gives t₀, τ, E₀ and s; τ and s are kept positive with a softplus. With the reference at 1 mV, t₀ is essentially the delay at ½ LSB.
- **Correction networks g, q:** one network of (|ΔV_in| on a linear or √ scale, z), with its value at ΔV_in = 0 subtracted. The correction is then zero at ΔV_in = 0 and negligible below 100 µV, so the extrapolated slopes are exactly τ(z) and s(z) by construction. A log₁₀|ΔV_in| input would let it absorb part of the slope. Linear or √: pick by validation error.
- **Energy uses the log-law form** (decided), not a C_eff·VDD² prior, which misses the ≈15 % rise toward metastability. Optional: write s = P(z)·τ(z) to share τ, with P the metastable power.
- Optional extra variants from the textbook's knowledge-based chapter, if time allows: the difference method (the network learns the residual from the formula) and prior-knowledge input (the formula's output is fed in as an extra input).
- Zhang's original KBNN (Wang & Zhang 1997) has explicit boundary, region and knowledge layers. This structure keeps the idea but not those layers: say so in the report.

**Frozen models (2026-10-30, exp_06)**

Sized by the course's training procedure (Zhang et al.), decided 2026-10-30. The full sizing record, width and depth, is `ann/SIZING.md`.
- **Target accuracy E_d = 0.5 %** RMS relative error over (t_d, E). That is about 0.5 ps on a 100 ps delay, half the 1 ps budget. In the metastability application a delay error δt changes the predicted error rate by about e^(δt/τ), so the need is δt ≪ τ ≈ 10 ps, i.e. about 1 ps.
- **Final size:** the smallest network with good learning, i.e. training and validation errors both ≤ E_d (mean over 5 seeds). Underlearning means training error > E_d. Overlearning means training error ≤ E_d < validation error.
- **One hidden layer:** it reaches E_d for every family, so no second layer (the plan's default).
- Same recipe for all: base training set, Adam 60k epochs, best-validation weights, 5 seeds. Stored in `ann/results/final.pt`; evaluated once (`ann/final_eval.py`).

| Family | Structure | Weights | Train / val RMS | Test t_d avg / max | Extrap t_d avg / max | Test E avg / max | Extrap E avg / max |
|---|---|---|---|---|---|---|---|
| ReLU MLP | 1 hidden layer × 50 (3-layer) | 352 | 0.39 / 0.42 % | 0.45 / 6.0 % | 4.2 / 16.4 % | 0.13 / 0.89 % | 0.52 / 2.4 % |
| tanh MLP (control) | 1 hidden layer × 12 (3-layer) | 86 | 0.45 / 0.46 % | 0.44 / 5.2 % | 3.6 / 20.8 % | 0.17 / 1.6 % | 2.7 / 10.8 % |
| KBNN | 1 hidden layer × 25 per block (4-layer) | 381 | 0.38 / 0.44 % | 0.45 / 3.5 % | 0.61 / 2.9 % | 0.10 / 0.66 % | 0.18 / 1.1 % |

- **t_d error in ps:**
  - Test: 0.44–0.46 ps on average for all three.
  - Extrapolation (1–100 µV, delays 175–345 ps): ReLU MLP 7.5 ps average / 32 ps worst, tanh MLP 6.5 / 38, KBNN 1.2 / 7.6.
- **Weights needed to reach E_d:** tanh MLP 86, ReLU MLP 352, KBNN 381. The knowledge does not make in-range fitting cheaper (its sub-networks are ReLU); it makes extrapolation work.
- **Superseded selection (exp_04/exp_05).** Rule: the lowest validation error unless a smaller model is within 5 %.
  - Noise-free data has no noise floor, so validation error falls about 20–25 % per doubling and never comes within 5 %. The rule picked the largest width tried: ReLU 1×640 (4482 weights for 5600 training values), tanh 2×80, KBNN 1×320.
  - Those networks overlearned: validation error was 3× the training error at ReLU 640 and KBNN 320, against about 1.05–1.2× at the exp_06 sizes.
  - Kept in `ann/results/final_exp05.pt` and `final_eval_exp05.csv` as the overlearning example. The extrapolation conclusion was the same there.
- **Depth (exp_05, ablation):** a second hidden layer made both ReLU families worse, but the tanh MLP 3–4× more accurate.
- Further changes only for a bug or an unexplained result. Test and extrap sets are not used for any choice.

**Training procedure (identical for all models)**
- Same data splits and scaling.
- **GPU** (decided): PyTorch on gondor's RTX 5080 (16 GB; torch 2.11, CUDA 13.0), float32 with TF32 off (the default). Train many models at once as one batched network (seeds × sizes); batching is what makes the GPU pay off for networks this small.
  - Benchmark of 4-40-2 ReLU networks, 2000 full-batch Adam steps: 1 model 0.5 s; 250 models 4 s (31 s in float64, since this GPU is slow at float64).
- Adam, with a short learning-rate tune per model. A quasi-Newton optimizer (L-BFGS) is optional, as a training-method comparison.
- Early stopping on the validation set.
- **Five random seeds** per configuration; report mean ± spread.
- Errors reported in physical units: % error in t_d and E, both the course's average and worst-case test error.

---

## 6. Comparisons (MLP vs KBNN)

| # | Comparison | Metric | Shown in |
|---|---|---|---|
| 1 | Accuracy on held-out data | average and worst-case % error, t_d and E | Table 3, Fig 3 (optional) |
| 2 | Fit to the physics curves | t_d vs ΔV_in overlays at several VCM / VDD / T slices | Fig 4 |
| 3 | **Extrapolation toward metastability** (key result) | error (ps) for 1–100 µV, never trained on | Fig 5 |
| 4 | Data efficiency | test error vs number of training samples (50 → 3000) | Fig 6 |
| 5 | Training cost | loss per epoch; epochs and wall-clock time to a target error; evaluation time per prediction | Fig 7, Table 4 |
| 6 | Interpretability (KBNN) | learned τ and t₀ vs values fitted directly to Spectre | Fig 8 (optional) |

---

## 7. Application: SAR ADC metastability error rate

A decision is metastable if it is not finished within the per-bit time budget T_budget, which follows from f_s, the sampling time and N. In the KBNN, the input difference at which that happens has a closed form:

    ΔV_meta = V_ref · exp( −(T_budget − t₀) / τ )

For a uniformly distributed input, the probability of a metastable event per conversion is about 2·ΔV_meta / V_LSB. That is dominated by the LSB decisions; the catastrophic MSB events are about 2·ΔV_meta / V_FS. These estimates are to be refined.

**Decided 2026-10-30** (code: `ann/meta.py`, `ann/exp_09_meta.py`; Spectre reference: `cadence/latch/scripts/gen_meta.py`):
- **ADC timing:** asynchronous SAR. Sampling takes 25 % of the period. The 10 comparisons then run back to back, each followed by T_oh = 200 ps (latch reset, SAR logic, DAC settling). A conversion fails if they don't fit in the window W = 0.75/f_s.
  - With these values the cliffs fall inside 50–400 MS/s, and 100 MS/s has a large margin.
  - The older synchronous picture (300 ps per comparison) would put the cliff near 130 MS/s.
- **Full scale and inputs:** full scale 2·VDD differential, so the largest residue is VDD; VCM = VDD/2; the input is uniform over the full scale. Noise and offset don't change the rate to first order.
- **Rate, exact for a deterministic delay model:** a sum over the 1023 comparison thresholds, rate = Σ 2·ΔV_meta,j / V_FS.
  - ΔV_meta,j is where t_d equals the time left after the other 9 decisions at that threshold.
  - KBNN closed form: ΔV_meta,j = 1 mV·exp(−(t_left,j − t₀)/τ).
  - Cross-check: brute-force Monte Carlo of whole conversions on the GPU.
- **Delays above 0.3 V** (MSB residues up to VDD) are clamped for the models, which is conservative; Spectre covers the full range.
- **Spectre reference:** t_d curves from 10 fV to VDD at VDD 0.9/1.0/1.1 V × 0/27/85 °C, with the 0.25 ps max step. The same rate calculation, so differences come only from the comparator model.
  - **Spectre floor** (nominal, `gen_meta.py floor`): the decision sign is correct down to 10 fV and wrong at 1 fV.
  - The delay follows the 1–100 µV log law within 0.1 ps to 1 nV, and drifts below it by 0.6–0.9 ps at 1 pV and 1.4–2 ps at 100 fV.
  - A 4× smaller time step moves it back by 0.2–0.5 ps, so part of the drift is numerical. Tighter tolerances (reltol ≤ 1e-7, vabstol ≤ 1e-15) don't converge.
  - So the reference is trusted down to rates of about 1e-10 (ΔV_meta ≈ 0.1 pV).
- **Limitation:** first comparisons with ideal sources. A 300 fF CDAC lengthens t_d by about 4 %, which shifts the cliff by a few %.

- **Output:** metastability error rate vs sampling rate, VDD and temperature, as predicted by the MLP and by the KBNN (Fig 9).
- **Validation:** direct Spectre simulations at tiny ΔV_in show which model is right.
- **Speed:** Spectre time per decision vs model time per evaluation, and what 10⁹ decisions would cost each way (Table 5).

---

## 8. Figures and tables

**Core**
- **Fig 1:** StrongARM schematic (Virtuoso and TikZ), plus transient waveforms at several ΔV_in showing how t_d is defined and how delay grows.
- **Fig 2:** MLP and KBNN structure diagrams.
- **Fig 4:** t_d vs ΔV_in, Spectre against both models, at several condition slices.
- **Fig 5:** extrapolation into the metastable region, with the untrained region shaded and an error panel.
- **Fig 6:** test error vs training-set size (interpolation and extrapolation), mean ± spread.
- **Fig 7:** training and validation loss curves per epoch, mean ± band.
- **Fig 9:** SAR metastability error rate vs sampling rate, MLP vs KBNN vs Spectre checks.
- **Table 1:** input/output variables, ranges, sampling, dataset sizes.
- **Table 2:** model structures (layers, neurons, parameter counts).
- **Table 3:** training and test errors (average and worst-case) for t_d and E.
- **Table 4:** training cost (epochs, seconds, time to target error) and evaluation time.

**Optional**
- **Fig 3:** parity plots (predicted vs Spectre).
- **Fig 8:** KBNN-learned τ and t₀ vs directly fitted values.
- **Table 5:** speedup over Spectre.

---

## 9. Timeline (to end of semester)

| Week | Dates (approx.) | Work |
|---|---|---|
| 0 | Oct 29 – Nov 1 | This plan; project setup; confirm the SAR target and the AI-use policy |
| 1 | Nov 2 – 8 | Final specs; GPDK045 gm/Id tables and bin check; latch design and testbench; spec verification |
| 2 | Nov 9 – 15 | Data-generation pipeline; main and extrapolation datasets; data quality checks (symmetry, monotonicity, numerical floor) |
| 3 | Nov 16 – 22 | MLP baseline and size sweep; KBNN; training procedure |
| 4 | Nov 23 – 29 | Comparisons 1–6; figures and tables |
| 5 | Nov 30 – Dec 6 | SAR metastability application; Spectre spot checks; report draft |
| buffer | Dec 7 – due date | Polish and submit |

---

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Spectre's numerical floor at tiny ΔV_in: tolerance noise, not ΔV_in, decides the result | Tight tolerances and small maximum time step; confirm results don't move when tolerances are halved; check ±ΔV_in symmetry and that t_d keeps increasing down to 1 µV |
| Memory between decisions (incomplete reset) | One comparison per simulation with a full reset; static dataset only |
| Large-ΔV_in regime departs from the log law | KBNN correction network g; report error by ΔV_in region |
| Mismatch offset not in the model | State it as a limitation; Monte Carlo offset is used only for spec verification |
| GPDK045 model bins and layout-dependent effects | Check bin edges; keep finger widths inside one bin; size with the netlisted (CDF) geometry |
| Scope creep | Core figures and tables first; optional items only if ahead of schedule |

---

## 11. Roles and tools

- **Cadence side:** latch schematic, testbenches, data generation and validation simulations, through Virtuoso / OCEAN / Spectre on `linux.doe.carleton.ca`. Built with AI assistance (Claude).
- **ANN side:** Jesse directs the model design, comparisons, analysis and the report. Claude writes the PyTorch code to Jesse's decisions (agreed 2026-10-30), in `ann/`.
- **To do:** confirm with Prof. Zhang what AI assistance is permitted, and acknowledge it in the report.

---

## 12. Open decisions

- [x] SAR target: 10-bit, **100 MS/s**, 1 V, VCM-based switching (VCM = 0.5 V), **LVT devices** (SVT first, changed to LVT after the first build; 2026-10-29).
- [x] Temperature range: **0–85 °C**. Process corners are not a model input (nominal tt only).
- [x] Comparator noise spec: **relaxed to ≤ 0.65 mV rms** (LSB/3); measured 0.60 mV (2026-10-30).
- [x] Energy model in the KBNN: **log-law form** like t_d (2026-10-30).
- [x] One network with both outputs; relative-MSE loss; ReLU MLP; training on the GPU (2026-10-30).
- [ ] Optional KBNN variants (difference method, prior-knowledge input): include or not.
- [x] Optimizer comparison (Adam vs L-BFGS): done (exp_02); L-BFGS matches 30k Adam epochs in 3000 iterations at similar wall time.
- [x] Models frozen (2026-10-30): sized by the course's procedure, target E_d = 0.5 % (exp_06; `ann/SIZING.md`). Section 5.
- [x] Report figures and tables (2026-10-30): Fig 1(a) TikZ schematic (`cadence/latch/tikz/strongarm.tex`), Fig 1(b) Spectre waveforms (`cadence/latch/scripts/fig1_waves.py`), Fig 2 structures (`ann/tikz/fig2_structures.tex`), Figs 4–9 and the sizing figure (`ann/figures.py`), Tables 1–6 (`ann/tables.py` → `ann/tables/`). All in `ann/figs/` as PDF.
- [x] SAR metastability application (section 7), 2026-10-30: Spectre reference at 9 conditions, rates by the threshold sum (checked by GPU Monte Carlo), Fig 9, 9b and Table 5. The KBNN gets the rate within 0.4–1.8× of Spectre; the MLPs are off by up to 10⁴× or predict no errors (`ann/README.md`).
- [x] Comparisons 2–6 on the frozen models: Figs 4, 4b, 5, 6, 7, 8, the sizing figure and Table 4 (`ann/figures.py`, exp_07, exp_08; results in `ann/README.md`).
