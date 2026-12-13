# Sharp deficit in the Gaussian stability Khinchin inequality for Steinhaus sums, 2 < p <= 4

Let `xi_j` be independent Steinhaus variables (uniform on the unit circle of C), `Z` a standard
complex Gaussian (`E|Z|^2 = 1`), and `a_1, ..., a_n` real with `sum a_j^2 = 1`.
Jakimiuk, Tang and Tkocz (arXiv:2506.22040, Math. Z.) proved
`E|sum a_j xi_j|^p <= E|Z|^p - c sum a_j^4` with a constant of the optimal order only in high
dimension. This repository proves that, for every `2 < p <= 4`, the **optimal** constant is

```
c*_p = min{ B(p), G(p) },
B(p) = 2 ( Gamma(1+p/2) - 2^{-p/2} Gamma(1+p) / Gamma(1+p/2)^2 )   (two term sum (xi1+xi2)/sqrt2)
G(p) = Gamma(1+p/2) p (p-2) / 16                                  (central limit / Edgeworth constant)
```

with a unique phase transition at `p* = 2.44679211357301385662...` (certified in
`[2.446792113, 2.446792114]`): `B < G` on `(2, p*)`, `B > G` on `(p*, 4)`, `B(4) = G(4) = 1`.
Below `p*` the two term vector is the extremiser, above `p*` the flat vectors are asymptotically
extremal. As `p -> 2`, `c*_p ~ (log 2 - gamma)(p - 2)`, whereas the previous constant
`p^2 (p-2)^2 / 128` is of order `(p-2)^2`.

Paper: [`paper/main.pdf`](paper/main.pdf).

## Proof outline
* Haagerup type Fourier formula for the deficit and the weighted AM-GM inequality reduce the
  problem to the one coefficient inequality `I(x,p) >= min{0, I(1/2,p)}` (Lemma A).
* Small coefficients `x <= 1/10`: Rayleigh sum expansion of `log J0` (Lemma 5.2, analytic, with an
  Arb-certified margin).
* `x in [1/10, 1/2]` (all `x <= 1` when `p >= 13/4`): Taylor model box certificates in `(1/x, p)`.
* A dominant coefficient `a_1^2 > 1/2` with `p < 13/4`: condition on the rest `R`, quadratic
  majorant of `sigma -> E|a + sqrt(sigma) xi|^p` (Lemma B) and a two term inequality (Lemma C).
* Threshold: sign certificates for `D = (B - G)/K_p` and its derivative.

## Verification (five layers): `./run_all.sh` prints `RUN_ALL_PASS`
| layer | file | content |
|---|---|---|
| (a) | `verify/verify_zero_float.py` | exact `Fraction` + Arb balls; re-verifies **every** box of `certs/*.json`, tilings, Bessel facts, small-x lemma, threshold, exact algebra, Corollary 1.3 ratios (Z11); AST audit `(0, 0, 0)` (no float literal, no `float()`, no math/numpy/mpmath) |
| (b) | `verify/hp_check.py` | independent 50 digit mpmath cross checks (40 checks) |
| (c) | `tests/` | `pytest -W error`, unit tests with adversarial negative controls |
| (d) | `lean/YM282.lean` | Lean 4.36.0, no imports, `-DwarningAsError=true`, no sorry/admit/native_decide, axioms within {propext, Quot.sound}: proof skeleton + exact certificate content |
| (e) | `paper/main.tex` | builds with zero LaTeX warnings, no overfull/underfull boxes, no en/em dashes |

Certificates are regenerated with `python verify/cert_lemmaA.py gen N` and
`python verify/cert_lemmaBC.py gen N`; `lean/gen_lean.py` and `paper/gen_numbers.py` derive the Lean
data and the paper's numbers from them.

Requirements: Python 3.12, `python-flint==0.9.0`, `mpmath==1.3.0`, `pytest`; Lean 4.36.0; TeX Live.

## Revision V2 (blind review fixes)
* `verify/engine.py:gy_direct`: on cells touching a zero of `J0`, `sup_{0<u<=Mu} u^y |log u|^j` over
  `y in [yl, yh]` is now bounded at `u = min(Mu, e^{-j/yl})` (the previous code used `e^{-j/yh}`, which
  underestimates); Lemma A certificate regenerated (same 164 boxes, min lower bound `9.6736e-5`).
* `verify/physical.py:E1`: the tail of `(e^w-1)/w` is bounded coefficient by coefficient for Taylor
  models via a Cauchy majorant, instead of a scalar bound; Lemma C certificate regenerated.
* Corollary 1.3: no global monotonicity claim on `(2, 4]`; proved decrease on `[p*, 4]`, certified ratio
  `c*_p/c_{p,2}` at `p*` in `[8.1675, 8.1676]` and certified grid values.
* `run_all.sh` / CI: `! grep` checks (ignored by `set -e`) replaced by explicit failures.

## License
MIT, see [LICENSE](LICENSE).
