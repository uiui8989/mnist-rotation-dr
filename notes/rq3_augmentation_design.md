# RQ3 design: training on randomly tilted digits, testing at one fixed angle

Working notes, 2026-12-04. Pilot notebook: `notebooks/rq3_augmentation_pilot.ipynb`; outputs in `results/rotation_augmentation_pilot/`.

## Question

If the training digits are also randomly rotated, do rotated test digits stay in their neighborhood and keep their label more often, and what does this cost on unrotated digits?

**Framing (coverage).** MNIST digits are not upright: each drawing already has a natural tilt $\tau_i$. A map fitted on clean digits has seen the natural range of tilts. Training with extra random tilt $\Theta_i\sim U[-w_{\text{train}},w_{\text{train}}]$ gives training tilts $\tau_i+\Theta_i$, a wider range. A test digit rotated by $\alpha$ has tilt $\tau_i+\alpha$. Hypothesis: augmentation helps most for $|\alpha|\le w_{\text{train}}$ (covered angles) and less beyond.

## Is the design logical?

Yes, with three points made explicit.

1. **Fixed test angle, one at a time.** Testing the whole batch at one $\alpha$ gives a clean dose–response curve in $\alpha$ and lets us compare covered ($|\alpha|\le w$) and uncovered angles directly. It also reuses the main study's test protocol, so $w_{\text{train}}=0$ is exactly the existing clean map and the RQ1/RQ2 curves become one line of the RQ3 figure. This is better than a random-angle test grid ($w_{\text{test}}$), which averages over angles and hides where the gain sits.
2. **Every measure is within a map.** Escape uses the test digit's own $0^\circ$ position on the same map and that map's 10th-neighbor radius $r_{i,10}$. So escape rates are comparable across $w_{\text{train}}$ even though the maps differ in scale.
3. **Rotate in place, keep $n=2000$.** Adding rotated copies would change $n$, and the frozen neighborhood sizes ($k$ for LE, Isomap, UMAP) were tuned at $n=2000$. In-place rotation keeps sample size fixed, so any change is due to tilt, not more data.

What the pilot showed about the framing: the natural spread is already large. For digit 1 (a clear long axis), the SD of principal-axis tilt in the training set goes $15.2^\circ\to15.5^\circ\to16.3^\circ\to17.6^\circ$ for $w_{\text{train}}=0,5,10,15$, which matches $\sqrt{\sigma_\tau^2+w^2/3}$. So $\pm15^\circ$ augmentation widens coverage only a little. This is why I recommend adding $w_{\text{train}}=30^\circ$ in the full run (see below).

## Conditions

- Training: $w_{\text{train}}\in\{0,5,10,15\}^\circ$, recommended $+30^\circ$. One $u_i\sim U[-1,1]$ per training digit, $\theta_i=w_{\text{train}}u_i$ (common random numbers across $w$, so curves in $w$ are smooth). Seed `[2027, split, draw]`.
- Test: all 2,000 development-test digits of the split, rendered at $\alpha\in\{0,\pm5,\pm10,\pm15,\pm20,\pm30\}^\circ$, one angle per batch.
- Maps: kernel PCA, LE, Isomap, UMAP with the frozen clean configurations (not retuned).

## Measures (per method, split, draw, $w_{\text{train}}$, $\alpha$)

| Measure | Definition | Role |
|---|---|---|
| Accuracy | 5-NN vote at $z_i(\alpha)$ equals true digit | **primary** |
| Gain | accuracy$(w,\alpha)-$accuracy$(0,\alpha)$, paired on the same digits | **primary** contrast |
| Label loss | among digits correct at $0^\circ$ on this map, share wrong at $\alpha$ | primary |
| Escape rate | $D_i(\alpha)=\lVert z_i(\alpha)-z_i(0)\rVert/r_{i,10}>1$ | secondary (see pilot) |
| Median $D$ | median of $D_i(\alpha)$ | secondary, does not saturate |
| Clean cost | accuracy and out-of-sample $J$ at $\alpha=0$, minus the $w=0$ value | primary for the "cost" half |
| Training tilt spread | SD and 5–95% range of principal-axis tilt of digit 1s in the training set | describes coverage |

Report $\pm\alpha$ separately in figures and averaged over sign in tables.

## Controls

1. **$w_{\text{train}}=0$ reproduces the main study.** Pilot: kernel PCA, LE and Isomap match `split_results.csv` exactly; UMAP differs by at most 2.1 pp, from a different `umap-learn` version in the pilot environment. The full run must use the team's environment.
2. **Interpolation sham.** Render each training digit at $+\theta_i$ and back at $-\theta_i$ ($w=15$): same extra blur, no net tilt. Separates "saw tilted digits" from "training images got smoother".
3. **Augmentation draws.** 3 draws of $\theta$ per $w>0$, to measure draw-to-draw noise.
4. **Splits.** All 5 development splits; paired differences within split.
5. Optional: UMAP fit seed varied at $w=0$, so $w=0$ also has a noise band.

## Cost

Pilot (1 split, 4 maps, 11 training sets, 11 angles): 15 min on 4 CPU cores. UMAP dominates (about 58 s per training set, mostly the 12 transforms); the other three take 5–8 s. Full run: 5 splits $\times$ (1 + 4 widths $\times$ 3 draws + sham) $= 70$ training sets per map, about 1.5 h, all on development data.

## Pilot results (split 0)

Figure: `results/rotation_augmentation_pilot/rq3_pilot_curves.png`.

Accuracy gain over clean training, percentage points, mean of 3 draws and of $\pm\alpha$:

| method | $w$ | 0° | 5° | 10° | 15° | 20° | 30° |
|---|---|---|---|---|---|---|---|
| kPCA | 5 | −0.1 | −0.2 | +0.1 | +0.2 | −0.3 | +0.4 |
| | 10 | −0.2 | −1.3 | −0.4 | −0.1 | −0.4 | +0.5 |
| | 15 | −7.3 | −7.8 | −5.9 | −5.6 | −5.8 | −2.2 |
| LE | 5 | −2.6 | −3.4 | −2.6 | −3.1 | −2.9 | −1.0 |
| | 10 | −3.1 | −3.5 | −3.0 | −2.7 | −1.5 | −0.2 |
| | 15 | −5.5 | −5.0 | −4.4 | −3.6 | −1.9 | +1.8 |
| Isomap | 5 | +0.8 | +2.1 | +2.0 | +0.7 | +2.5 | +2.7 |
| | 10 | −3.7 | −3.2 | −2.3 | −2.9 | −0.3 | +0.4 |
| | 15 | −10.4 | −9.9 | −8.6 | −8.2 | −4.3 | −0.6 |
| UMAP | 5 | −0.2 | −0.7 | −0.6 | +0.7 | +0.9 | +0.4 |
| | 10 | −0.7 | −1.2 | −0.5 | +1.3 | +1.8 | +2.1 |
| | 15 | −0.4 | −1.2 | −0.3 | +2.0 | +4.0 | +5.4 |

Draw-to-draw range of accuracy: median 2.8 pp, max 12.7 pp (Isomap).

Reading:

- **No coverage gain.** Inside the covered range ($|\alpha|\le w$) no map improves; the graph maps (LE, Isomap) and kernel PCA lose 3–10 pp at $w=15$.
- **UMAP gains only beyond the trained range**: +4.0 pp at $20^\circ$, +5.4 pp at $30^\circ$ for $w=15$, with label loss at $\pm30^\circ$ falling from 37% to 30%. Clean cost for UMAP is about zero (87.9% vs 87.5%). This is above the median draw noise but is one split.
- **Clean cost is real for the other maps**: clean accuracy at $w=15$ falls by 7 pp (kPCA), 5.5 pp (LE), 10 pp (Isomap). Clean $J$ moves by less than 0.015.
- **Sham ≈ clean** (or slightly better), so the losses come from the tilt, not the interpolation blur.
- **Escape rate barely moves** (within 3 pp, except at $\pm5^\circ$ with $w=15$: kPCA +17 pp, Isomap +8 pp, both upward) and saturates near 90–97% beyond $15^\circ$. It does not discriminate between training conditions, so it should be secondary; median $D$ is the better continuous version.

## Recommended full run

- Keep the design; add $w_{\text{train}}=30^\circ$ to test coverage with a real widening of the tilt range.
- Primary outcomes: accuracy gain and label loss vs $\alpha$, plus clean cost at $0^\circ$. Escape and median $D$ secondary.
- 5 splits $\times$ 3 draws, sham at the largest $w$, team environment for UMAP.
- State as a limitation that hyperparameters stay frozen at the clean selection; small-$k$ graphs (Isomap $k=5$, LE $k=12$) may be the reason augmentation hurts them.
