# Mathematical & Numerical Reference

All formulas below are implemented exactly as written. The relevant source file is given for each section.

## 1. Quantum states and gates (`backend/quantum/`)

**State.** An n-qubit pure state is |ψ⟩ = Σₖ αₖ |k⟩ with Σ|αₖ|² = 1. Basis index k = Σⱼ qⱼ 2^(n−1−j) (**big-endian**: qubit 0 is the leftmost bit).

**Gates.** All matrices are unitary to machine precision (tested):

| Gate | Matrix |
|---|---|
| X, Y, Z | Pauli matrices |
| H | (1/√2)[[1, 1], [1, −1]] |
| S, T | diag(1, i), diag(1, e^{iπ/4}) |
| √X | ½[[1+i, 1−i], [1−i, 1+i]] |
| RX(θ), RY(θ), RZ(θ) | exp(−iθσ/2) |
| P(λ) | diag(1, e^{iλ}) |
| U(θ, φ, λ) | [[cos θ/2, −e^{iλ} sin θ/2], [e^{iφ} sin θ/2, e^{i(φ+λ)} cos θ/2]] |
| C-U | \|0⟩⟨0\| ⊗ I + \|1⟩⟨1\| ⊗ U (applied to the control = 1 slice only) |

**Application.** The state is reshaped to a tensor ψ[q₀, …, q_{n−1}] and U is contracted with the target axes (`np.tensordot`). The cost is O(2ⁿ) per single-qubit gate, and the full 2ⁿ × 2ⁿ operator is never formed.

**Measurement.** P(k) = |αₖ|² (Born rule). Terminal measurements are sampled from the exact marginal distribution. With mid-circuit measurements, each shot is simulated as a trajectory with projective collapse ψ → Πₘψ / ‖Πₘψ‖.

**Per-qubit diagnostics.** ρ_q = Tr_{others}|ψ⟩⟨ψ|; Bloch vector r = (Tr ρX, Tr ρY, Tr ρZ); purity Tr ρ²; entropy S = −Σ λ log₂ λ.

## 2. Density matrices & entanglement (`density.py`, `bell.py`)

- Partial trace by contracting ket/bra axes of the reshaped ρ.
- Von Neumann entropy from the eigenvalues of ρ, discarding λ < 10⁻¹².
- **Concurrence** (Wootters): ρ̃ = (Y⊗Y)ρ*(Y⊗Y). λᵢ are the square roots of the eigenvalues of √ρ ρ̃ √ρ in descending order, and C = max(0, λ₁ − λ₂ − λ₃ − λ₄). Matrix square roots are taken via `eigh` with clipping, which is stable for singular ρ.
- **Werner state** ρ_p = p|B⟩⟨B| + (1 − p)I/4. Analytically, C = max(0, (3p − 1)/2) and S_CHSH,max = 2√2 p (both verified in the tests).
- **CHSH.** A(θ) = cos θ Z + sin θ X, E(a, b) = Tr[ρ A(a)⊗B(b)], S = E(a,b) − E(a,b′) + E(a′,b) + E(a′,b′). Optimal angles for |Φ⁺⟩ are a = 0, a′ = π/2, b = π/4, b′ = 3π/4, giving S = 2√2.
- **Sampling.** For each setting, outcome pairs are drawn multinomially from P(±,±) = Tr[ρ Π_a^± ⊗ Π_b^±]. Ê = (N₊₊ + N₋₋ − N₊₋ − N₋₊)/N, σ_Ê² = (1 − Ê²)/N and σ_S = √Σσ_Ê².
- **LHV model.** Each pair shares λ ~ U[0, 2π) and outcomes are A = sign cos(a − λ), B = sign cos(b − λ), so E = 1 − 2|a − b|/π. Any LHV model satisfies |S| ≤ 2.
- **Bipartite entropy of circuit states.** The Schmidt coefficients are √(eigenvalues of ρ_A).

## 3. Schrödinger solver (`physics/schrodinger.py`, `potentials.py`)

**Units.** Length in nm, energy in eV, time in fs, mass in mₑ. Constants (CODATA 2018): ħ = 0.6582119569 eV·fs, ħ²/2mₑ = 0.0380998212 eV·nm², and C(μ) = 0.0380998212/μ.

**Equation.** −C ψ″ + V ψ = E ψ.

**Discretisation.** Uniform interior grid x₁ … x_N with spacing Δx and Dirichlet walls ψ₀ = ψ_{N+1} = 0:

  H_ii = 2C/Δx² + V_i, H_{i,i±1} = −C/Δx²

H is real-symmetric tridiagonal, and the lowest eigenpairs come from LAPACK (`eigh_tridiagonal`). Eigenvalue error is O(Δx²). Eigenvectors are normalised so that Σ|ψᵢ|²Δx = 1.

**Observables.** ⟨x⟩ and Δx by quadrature. ⟨p²⟩ = ħ²∫|ψ′|²dx (integration by parts, valid with Dirichlet BCs). ⟨T⟩ = C∫|ψ′|²dx, ⟨V⟩ = ∫V|ψ|²dx. The uncertainty ratio Δx·Δp/(ħ/2) must be ≥ 1 and equals 1 for the oscillator ground state.

| Potential | V(x) | Analytic check |
|---|---|---|
| Infinite well | 0 on (0, L) | Eₙ = C(nπ/L)² |
| Harmonic | (ħω)²/(4C)·x² (= ½mω²x²) | Eₙ = ħω(n + ½); virial ⟨T⟩ = ⟨V⟩ |
| Finite well | −V₀ for \|x\| < a/2 | bound iff −V₀ < E < 0 |
| Double well | V₀((x/b)² − 1)² | tunnelling splitting (no closed form) |
| Linear | F·x, wall at 0 | Eₙ = \|aₙ\|(CF²)^{1/3}, aₙ = Airy zeros |

**Domain choices.** The harmonic domain is ±1.6 × the classical turning point of the n = 30 level. The finite-well domain extends ≥ 12 decay lengths beyond the well. States above the continuum threshold are flagged as "not bound" because they are artefacts of the finite box.

## 4. Tunnelling (`physics/tunneling.py`)

**Transfer matrix.** In region j, ψ = Aⱼe^{ikⱼx} + Bⱼe^{−ikⱼx} with kⱼ = √((E − Vⱼ)/C), which is imaginary inside barriers. Continuity of ψ and ψ′ at x gives (A, B)_{j+1} = M_{j+1}(x)⁻¹ Mⱼ(x)(A, B)ⱼ with M(x) = [[e^{ikx}, e^{−ikx}], [ike^{ikx}, −ike^{−ikx}]]. With no wave incident from the right, T = (k_out/k_in)|A_out|². The case E = Vⱼ is regularised by a 10⁻⁹ eV shift.

**Closed form (rectangular barrier).**
- E < V₀: T = [1 + V₀² sinh²(κa)/(4E(V₀ − E))]⁻¹
- E > V₀: T = [1 + V₀² sin²(qa)/(4E(E − V₀))]⁻¹
- E = V₀: T = [1 + V₀a²/(4C)]⁻¹

The step potential satisfies T = 4kq/(k + q)² (tested).

**Wave packet.** ψ₀ = (2πσ²)^{−1/4} exp(−(x − x₀)²/4σ² + ik₀x) with k₀ = √(E₀/C). It is propagated with the Crank–Nicolson (Cayley) scheme

  (1 + iHΔt/2ħ) ψⁿ⁺¹ = (1 − iHΔt/2ħ) ψⁿ,

which is exactly unitary, so the norm is conserved to round-off (≈10⁻¹²). A sparse LU factorisation is computed once. Δt is chosen so that Δt·max(E₀, V₀)/ħ ≤ 0.02 (400–8000 steps), and Δx ≤ λ/8 is enforced.

**Comparison.** T̄ = ∫|φ(k)|²T(E(k))dk with |φ(k)|² Gaussian of width σ_k = 1/(2σ), evaluated with the barrier width *as represented on the grid* (cell-centred). Agreement is typically within 1%. The residual comes from finite-difference dispersion: E_FD(k) = (2C/Δx²)(1 − cos kΔx).

## 5. Double slit (`physics/wave_particle.py`)

λ = 2π√(C/E) (de Broglie). In the Fraunhofer regime, I(θ) ∝ cos²(πd sinθ/λ)·sinc²(πw sinθ/λ), and y = L tanθ. With which-path information η, I = (1 − η)I_coh + ηI_incoh, where I_incoh is the single-slit envelope. Each pattern is normalised to unit area before mixing. Detections are Monte Carlo samples from the normalised I(y). Visibility V = (I_max − I_min)/(I_max + I_min) is measured within one fringe of the centre.

## 6. Quantum machine learning (`backend/machine_learning/`)

**Preprocessing** (fitted on the training split only): stratified split → StandardScaler → PCA to n_qubits components when there are more features than qubits → MinMax to [0, π]. Test data are clipped to [0, π].

**Feature maps.**
- Angle encoding: ⊗ᵢ RY(xᵢ)|0⟩.
- ZZ map (Havlíček et al. 2019): [H^{⊗n} Πᵢ P(2xᵢ) Π_{i} CX_{i,i+1} P(2(π − xᵢ)(π − x_{i+1})) CX_{i,i+1}]^{reps}.

**VQC.** W(θ) = Π_l [CX-ring · ⊗ᵢ RZ(θ_{l,i,1}) RY(θ_{l,i,0})], f = ⟨Z₀⟩, p(y = 1) = (1 − f)/2, with binary cross-entropy loss. The exact parameter-shift gradient is ∂f/∂θ = [f(θ + π/2) − f(θ − π/2)]/2, chained through ∂L/∂f = −½(p − y)/(p(1 − p))/B. The optimiser is Adam. Cost per gradient: 2·P·B circuit evaluations. Optional shot noise: ⟨Z⟩ ≈ 2·Binomial(N, (1 + ⟨Z⟩)/2)/N − 1.

**Hybrid QNN.** L × [AngleEmbedding(x, RY) → StronglyEntanglingLayers] → ⟨Zᵢ⟩ᵢ → Linear → sigmoid (PennyLane `default.qubit`, backprop, PyTorch Adam). The hardware-equivalent cost estimate is (1 + 2P_q) evaluations per sample per step.

**Quantum kernel.** k(x, x′) = |⟨φ(x)|φ(x′)⟩|², used as a precomputed-kernel SVC. Kernel–target alignment A = ⟨K, yyᵀ⟩_F/(‖K‖_F‖yyᵀ‖_F) with y ∈ {±1}. The hardware cost is N(N − 1)/2 + N_test·N_train compute–uncompute circuits.

## 7. Benchmark statistics (`simulations/benchmark.py`)

For repeat r, the split seed is seed + r and all models share the same arrays. The table reports mean ± sample standard deviation (ddof = 1). Models within one standard deviation of the best are reported as indistinguishable. Timing uses `perf_counter` after an untimed library warm-up. Memory is the tracemalloc peak, which covers the Python heap including NumPy buffers but excludes PyTorch's native allocator.
