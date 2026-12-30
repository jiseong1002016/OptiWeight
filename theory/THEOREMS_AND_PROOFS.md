# Theoretical Foundations of Weight-Space Compilation for Optimal Lightweight Neural Control

> **Scope**: This document gives the statements and proofs behind *"OptiWeight: Analytical Weight-Space Compilation for Optimal Lightweight Neural Control"*. It covers $d$-dimensional, $m$-constraint strongly convex control laws (box bounds, polyhedral CBFs, inscribed elliptic friction cones), weight counts and separation from depth-2 and smooth architectures, the cost of sound certification, composition with gated units, INT8 (W8-B16) stability for $m \le d$, and guard bands for compiled hysteresis.
>
> **What is not claimed**: no theorem here shows that gradient descent fails; finite loop counts guarantee the actuator box but not $Au \le b$; and for $m > d$ no computable contraction factor is available.

---

## 0. Standing Notation & Explicit Assumptions

Let $u \in \mathbb{R}^d$ denote the control action, $x \in \mathbb{R}^{n_x}$ the robot state/observation vector, and consider the parametric constrained quadratic optimal control problem:
$$\begin{aligned}
u^\star(x) \;=\; \arg\min_{u \in \mathcal{B}(x)} \;\;& f(u; x) := \frac{1}{2} u^\top Q u + q(x)^\top u \\
\text{s.t.} \;\;& A u \le b(x), \qquad \mathcal{B}(x) := [l(x),\, h(x)] \subseteq \mathbb{R}^d,
\end{aligned} \tag{P}$$
where $l(x) < h(x)$ componentwise (with $l_j = -\infty, h_j = +\infty$ permitted when coordinate $j$ is unconstrained), $A \in \mathbb{R}^{m \times d}$ encodes $m$ linear inequality constraints (polyhedral Control Barrier Functions (CBFs), actuator/torque couplings, and/or $p$-facet inner-approximated elliptic friction cones), and the problem parameters $(q(x), b(x), l(x), h(x))$ are affine functions of $x$ (or computed by a bounded-range front-end encoder).

Throughout, $\|\cdot\|_2$, $\|\cdot\|_1$, $\|\cdot\|_\infty$ denote vector norms; $\|M\|_2 = \sigma_{\max}(M)$ and $\|M\|_F$ denote spectral and Frobenius norms; $\operatorname{nnz}(M)$ denotes the count of nonzero scalar entries; $[v]_+ := \max(v, 0) = \operatorname{ReLU}(v)$ applies elementwise; $\Pi_{\mathcal{C}}$ denotes Euclidean projection onto a closed convex set $\mathcal{C}$; and $|M|$ denotes the entrywise absolute value of $M$.

We enforce the following **explicit assumptions** (referenced precisely in every theorem):
- **Assumption A1 (Strong Convexity & Smoothness)**: $Q = Q^\top \succ 0$ satisfies $\mu I_d \preceq Q \preceq L I_d$ with $0 < \mu \le L < \infty$ and condition number $\kappa := L / \mu \ge 1$.
- **Assumption A2 (Slater's Condition / Strict Feasibility)**: For every $x \in \mathcal{X}$ in the operating domain, there exists $\tilde{u}(x) \in \mathcal{B}(x)$ and $\gamma > 0$ such that $A \tilde{u}(x) \le b(x) - \gamma \mathbf{1}_m$ (guaranteeing zero duality gap, attainment of a primal-dual KKT pair $(u^\star, \lambda^\star)$ with $\lambda^\star \in \Lambda^\star \neq \emptyset$, and bounded dual sublevel sets).
- **Assumption A3 ($s$-Row-Sparse Control Structure)**: Each constraint row $a_i^\top$ of $A$ couples at most $s_A = O(1)$ control coordinates ($\operatorname{nnz}(A) \le s_A m$), and $Q$ is diagonal (or $s_Q$-row-sparse with $\operatorname{nnz}(Q) \le s_Q d$, $s_Q = O(1)$). (All bounds are first stated in terms of general $\operatorname{nnz}(Q), \operatorname{nnz}(A)$ before specializing to $O(d + m)$ under A3.)
- **Assumption A4 (Full-Row-Rank / LICQ Regime, when explicitly invoked)**: $\sigma_{\min}(A) > 0$ (which requires $m \le d$). When $m > d$ (e.g., multi-facet friction cones plus multi-CBF constraints), we explicitly drop A4 and rely only on A1–A2 via Quadratic Functional Growth.
- **Assumption A5 (Activation & Arithmetic Model)**: Compiled solver blocks use standard $\operatorname{ReLU}(z) = \max(z, 0)$ activations (unnormalized residual Transformer / ReLU-MLP / GRU architecture). Real-arithmetic claims hold over $\mathbb{R}$; bit-exact IEEE-754 claims explicitly specify binary32 (`float32`) or `W8-B16` fixed-point/FP16 rounding rules.

---

## 1. Theorem 1 — Exact Analytical Compilation & Geometric Contraction

### Statement

**Theorem 1 (Exact Analytical Compilation, Minimal Sparse NNZ, and Geometric KKT Contraction).**
Consider the parametric constrained QP (P) under **Assumptions A1–A2**, and let $u^\star(x)$ be its unique global optimum.

1. **(Exact Box-Constrained Compilation — General Sparse $Q \succ 0$):**
   When $m = 0$ (box constraints $\mathcal{B} = [l, h]$ only), one projected gradient (PG) step $u^{(k+1)} = \Pi_{[l, h]}(u^{(k)} - \eta (Q u^{(k)} + q))$ with $\eta = \frac{2}{\mu + L}$ compiles with **zero approximation error** over $\mathbb{R}$ into a single weight-tied 1-layer residual ReLU block $\Phi_{\text{PG}}$ of width $4d$ and exact nonzero weight count
   $$\operatorname{nnz}(\Phi_{\text{PG}}) = 2\operatorname{nnz}(I_d - \eta Q) + 12d \;\stackrel{\text{A3}}{=}\; O(d).$$
   For any $u^{(0)} \in \mathbb{R}^d$ and every loop count $K \ge 1$, the $K$-loop network output $u^{(K)} = \Phi_{\text{PG}}^K(u^{(0)})$ satisfies:
   - **Anytime exact feasibility**: $u^{(K)} \in [l, h]$ for all $K \ge 1$;
   - **Global geometric contraction**:
     $$\|u^{(K)} - u^\star\|_2 \;\le\; \rho_{\text{PG}}^K \|u^{(0)} - u^\star\|_2, \qquad \rho_{\text{PG}} := \frac{L - \mu}{L + \mu} = \frac{\kappa - 1}{\kappa + 1} < 1.$$

2. **(Exact Constrained QP Compilation — Box + Polyhedral CBF + Inscribed Elliptic Friction Cone):**
   Suppose $Q = \operatorname{diag}(Q_1, \dots, Q_d)$ satisfies A1 (or $\mathcal{B} = \mathbb{R}^d$ with sparse-invertible $Q$; see Remark 1.2 for non-diagonal sparse $Q$ via PDHG without inversion). Define the exact Dual Projected Gradient (DPG) operator
   $$\lambda^{(k+1)} = \operatorname{ReLU}\!\big(\lambda^{(k)} + \alpha (A u^{(k)} - b)\big), \qquad u^{(k+1)} = \Pi_{[l, h]}\!\big(-Q^{-1}(q + A^\top \lambda^{(k+1)})\big), \tag{1}$$
   initialized at $\lambda^{(0)} = \mathbf{0}$, $u^{(0)} = \Pi_{[l, h]}(-Q^{-1} q)$, with step size $\alpha > 0$. Then:
   - **(Exact Zero-Error Compilation & $O(d + m)$ NNZ)**: One iteration of Eq. (1) compiles **identically (zero error over $\mathbb{R}$)** into a weight-tied 2-sublayer unnormalized Looped Transformer / ReLU residual block $\Phi_{\text{DPG}}$ operating on residual stream $z^{(k)} = [u^{(k)}; \lambda^{(k)}; q; b; l; h] \in \mathbb{R}^{4d+2m}$ (Layer 0: dual ascent, $3m$ ReLUs [or $2m$ for $\lambda^{(0)} \ge 0$]; Layer 1: primal box solve, $4d$ ReLUs) with exact nonzero count
     $$\operatorname{nnz}(\Phi_{\text{DPG}}) = 3\operatorname{nnz}(A) + 12d + 7m \;\stackrel{\text{A3}}{\le}\; 12d + (3s_A + 7)m = O(d + m),$$
     completely independent of target accuracy $\epsilon$ and loop count $K$.
   - **(Anytime Feasibility & Exact Primal Stationarity)**: For every $K \ge 1$, the compiled iterate $(u^{(K)}, \lambda^{(K)})$ satisfies **exact** box feasibility $u^{(K)} \in [l, h]$, **exact** dual feasibility $\lambda^{(K)} \ge 0$, and **exact** primal stationarity $0 \in Q u^{(K)} + q + A^\top \lambda^{(K)} + N_{\mathcal{B}}(u^{(K)})$.
   - **(Explicit Geometric Contraction & KKT Residual Decay)**: Let $L_d := \|A Q^{-1/2}\|_2^2 \le \|A\|_2^2 / \mu$, let $\psi(\lambda) := -\min_{u \in \mathcal{B}} \{f(u) + \lambda^\top (A u - b)\}$ be the convex negative dual objective with minimum $\psi^\star = -f(u^\star)$, and define the natural KKT residual
     $$r_{\text{KKT}}(u^{(K)}, \lambda^{(K)}) := \frac{1}{\alpha}\big\|\lambda^{(K)} - \operatorname{ReLU}\big(\lambda^{(K)} + \alpha (A u^{(K)} - b)\big)\big\|_2,$$
     which vanishes if and only if $(u^{(K)}, \lambda^{(K)})$ is an exact KKT pair and upper-bounds the primal constraint violation $\|[A u^{(K)} - b]_+\|_2 \le r_{\text{KKT}}(u^{(K)}, \lambda^{(K)})$.
     - **(a) Full row rank, $m \le d$, no active box (A1, A2, A4, $\mathcal{B} = \mathbb{R}^d$)**: This is the only constrained case with an explicit contraction factor, and the only one Proposition 1 covers. With $\mu_d := \lambda_{\min}(A Q^{-1} A^\top) \ge \sigma_{\min}(A)^2 / L > 0$ and $\alpha = \frac{2}{\mu_d + L_d}$, the contraction factor $\rho_{\text{dual}} := \frac{L_d - \mu_d}{L_d + \mu_d} < 1$ guarantees for all $K \ge 1$:
       $$\|\lambda^{(K)} - \lambda^\star\|_2 \le \rho_{\text{dual}}^K \|\lambda^{(0)} - \lambda^\star\|_2, \quad \|u^{(K)} - u^\star\|_2 \le \frac{\|A Q^{-1/2}\|_2}{\sqrt{\mu}} \rho_{\text{dual}}^K \|\lambda^{(0)} - \lambda^\star\|_2, \quad r_{\text{KKT}}^{(K)} \le \rho_{\text{dual}}^K r_{\text{KKT}}^{(0)}.$$
     - **(b) Over-constrained $m > d$, or an active box $\mathcal{B} = [l, h]$ (A1–A2 only)**: If $m > d$, then $A Q^{-1} A^\top$ is singular, so $\mu_d = 0$ and **$\rho_{\text{dual}} = 1$**: the multipliers need not be unique and Dual-PG has no contraction factor in $\|\lambda - \lambda^\star\|_2$. What remains is a rate in the dual objective. With $\alpha = 1/L_d$, the trajectory remains in the Slater-compact sublevel set $\mathcal{S}_0 = \{\lambda \ge 0 : \psi(\lambda) \le \psi(\lambda^{(0)})\}$ with $\|\lambda\|_1 \le (f(\tilde{u}) + \psi(\lambda^{(0)}))/\gamma$. The convex piecewise-quadratic function $\psi$ satisfies Quadratic Functional Growth (QFG) $\psi(\lambda) - \psi^\star \ge \frac{\mu_{\text{eff}}}{2}\operatorname{dist}(\lambda, \Lambda^\star)^2$ on $\mathcal{S}_0$ for a problem-dependent constant $\mu_{\text{eff}} > 0$, yielding both the unconditional non-asymptotic rate $\psi(\lambda^{(K)}) - \psi^\star \le \frac{L_d \operatorname{dist}(\lambda^{(0)}, \Lambda^\star)^2}{2K}$ and global geometric contraction with factor
       $$\rho_{\text{QFG}} := \begin{cases} 1 - \dfrac{\mu_{\text{eff}}}{4 L_d}, & \mu_{\text{eff}} \le 2 L_d, \\[6pt] \dfrac{L_d}{\mu_{\text{eff}}}, & \mu_{\text{eff}} > 2 L_d \end{cases} \;<\; 1,$$
       which implies for every $K \ge 1$:
       $$\psi(\lambda^{(K)}) - \psi^\star \le \rho_{\text{QFG}}^K \big(\psi(\lambda^{(0)}) - \psi^\star\big),$$
       $$\|u^{(K)} - u^\star\|_2 \le \sqrt{\frac{2}{\mu}\big(\psi(\lambda^{(0)}) - \psi^\star\big)}\,\rho_{\text{QFG}}^{K/2}, \qquad \|[A u^{(K)} - b]_+\|_2 \le r_{\text{KKT}}^{(K)} \le \sqrt{2 L_d \big(\psi(\lambda^{(0)}) - \psi^\star\big)}\,\rho_{\text{QFG}}^{K/2}.$$
       The constant $\mu_{\text{eff}}$ exists but is **not computed**. Even in case (a), where the factor is explicit, "$K = O(\log(1/\epsilon))$" can hide a very slow rate: with two active walls in the plane at an angle of 1.0, 0.1 and 0.01 rad, $\rho_{\text{dual}}$ is 0.54, 0.995 and 0.99995, and Dual-PG needs 24, 2479 and 156477 loops to reach $10^{-4}$, at identical NNZ.
     - **(c) Over-relaxed ADMM, any $m$ (A1–A2 only)**: Benchmark T2 has 3 barrier rows in 2 dimensions, so it falls under (b), and it is solved by this iteration instead. Let $E = [I_d; A]$, $\mathcal{C} = [l, h] \times (-\infty, b]$, $\rho > 0$, relaxation $\alpha_r \in (0, 2)$ (T2: $\rho = 3$, $\alpha_r = 1.6$), and iterate
       $$u^{k+1} = (Q + \rho E^\top E)^{-1}\big(\rho E^\top (z^k - y^k) - q\big), \quad v^{k+1} = \alpha_r E u^{k+1} + (1 - \alpha_r) z^k + y^k, \quad z^{k+1} = \Pi_{\mathcal{C}}(v^{k+1}), \quad y^{k+1} = v^{k+1} - z^{k+1}. \tag{1c}$$
       Every step is affine or a ReLU projection, so (1c) also compiles exactly into a weight-tied ReLU loop. Here $u_{\text{out}}^{(K)}$ is the **box part of $z^K$**, which is what `wsp_compile` returns. (The hand-specialized T2 benchmark network in the paper returns the linear-solve iterate $u^K$ instead. It satisfies the box only up to the convergence error, not exactly.) Let $v^\star$ be any fixed point. Then for every $K \ge 1$:
       $$u_{\text{out}}^{(K)} \in [l, h] \text{ exactly}, \qquad \|v^{K+1} - v^K\|_2 \le \sqrt{\tfrac{\alpha_r}{2 - \alpha_r}}\,\frac{\|v^1 - v^\star\|_2}{\sqrt{K}} \quad \text{(squared residual } O(1/K)\text{)},$$
       $$[A u_{\text{out}}^{(K)} - b]_+ \;\le\; \frac{1}{\alpha_r}\big[[-A \;\; I_m](v^{K+1} - v^K)\big]_+ \;\text{ componentwise}, \qquad \big\|[A u_{\text{out}}^{(K)} - b]_+\big\|_2 \;\le\; \delta_K := \sqrt{\frac{1 + \|A\|_2^2}{\alpha_r (2 - \alpha_r)}}\;\frac{\|v^1 - v^\star\|_2}{\sqrt{K}}. \tag{1d}$$
       Convergence is eventually linear, because the update is piecewise affine, but the rate constant is again not computed.
   - **(What finite $K$ does and does not guarantee)**: For every $K \ge 1$, (a)–(c) guarantee the box $[l, h]$. **None of them guarantees $A u \le b$ at finite $K$.** To guarantee it, solve with the tightened right-hand side $b - \delta$, where $\delta$ bounds the truncation error of the *tightened* problem over $\mathcal{X}$ and is smaller than the Slater margin $\gamma$. The bound $\delta_K$ in (1d) contains the unknown $v^\star$, so it describes the rate rather than supplying a number in advance, and it is loose: on 400 T2-type instances it is still 2.6 at $K = 96$, where the largest measured violation is $1.7\times 10^{-6}$. In practice the violation of a given output is checked directly by evaluating $A u_{\text{out}} - b$, which costs $\operatorname{nnz}(A)$ multiplications. A margin tuned on samples is an empirical margin, not a guarantee. A separate closing step can restore exact feasibility where one exists: for $d = 2$ with suitable wall signs, `wsp_compile` appends a clamp of $u_1$ and then $u_2$ to their feasible intervals. That property comes from the closing step, not from the loop, and the clamped point is optimal only once the loop has converged.

3. **(Elliptic Friction-Cone Compilation Corollary)**:
   Because a finite ReLU network is continuous piecewise-affine, an exact curved second-order elliptic friction cone $\mathcal{K}_{\mu_x,\mu_y} = \{(u_x, u_y, u_n) : \sqrt{(u_x/\mu_x)^2 + (u_y/\mu_y)^2} \le u_n\}$ in control variables $(u_x, u_y, u_n)$ cannot be represented with zero error by finitely many ReLUs. Instead:
   - **(i) Inscribed $p$-Facet Polyhedral Cone**: Replacing $\mathcal{K}_{\mu_x,\mu_y}$ by the $p$-facet inscribed polyhedral cone $\mathcal{K}^{(p)} = \{u : \cos(\tfrac{2\pi j}{p})\tfrac{u_x}{\mu_x} + \sin(\tfrac{2\pi j}{p})\tfrac{u_y}{\mu_y} \le \cos(\tfrac{\pi}{p}) u_n,\; j=0,\dots,p-1\}$ yields $\mathcal{K}^{(p)} \subseteq \mathcal{K}_{\mu_x,\mu_y}$ (**strictly 0% friction-cone violation**), row-sparsity $s_A = 3$ ($\operatorname{nnz}(A_{\text{cone}}) = 3p$), **zero compilation error** of the *inscribed-cone* problem into $\Phi_{\text{DPG}}$ (the optimum of the smooth cone generally differs), and relative conservative tightness $1 - \cos(\pi/p) \le \frac{\pi^2}{2p^2}$ (e.g., $1.9\%$ at $p=16$ with $48$ cone NNZ).
   - **(ii) Observation-Conditioned Elliptic Cone**: When tangential forces/torques $(F_x, F_y, \tau)$ are measured in $x$ and normal force $u_n$ is the control variable, the exact elliptic cone $u_n \ge F_{\text{slip}}(x) := (\sqrt{F_x^2 + F_y^2} + |\tau|/r_{\text{eff}})/(2\mu)$ is an affine constraint in $u_n$ and compiles with **exact zero error** relative to the true elliptic cone.

---

### Complete Proof of Theorem 1

**Proof of Part 1 (Box-Constrained PG Compilation & Contraction).**
For any $v, l, h \in \mathbb{R}^d$ with $l \le h$, evaluate the 2-ReLU box projection coordinatewise:
$$l_j + \operatorname{ReLU}(v_j - l_j) - \operatorname{ReLU}(v_j - h_j) = \begin{cases} l_j + 0 - 0 = l_j, & v_j < l_j, \\ l_j + (v_j - l_j) - 0 = v_j, & l_j \le v_j \le h_j, \\ l_j + (v_j - l_j) - (v_j - h_j) = h_j, & v_j > h_j, \end{cases}$$
which equals $\Pi_{[l,h]}(v)_j$ identically. Using the exact 2-ReLU identity $l_j - u_j = \operatorname{ReLU}(l_j - u_j) - \operatorname{ReLU}(u_j - l_j)$, we rewrite $u^{(k+1)} = \Pi_{[l,h]}(\tilde{u}^{(k)})$ with $\tilde{u}^{(k)} = (I_d - \eta Q) u^{(k)} - \eta q$ in pure residual form:
$$u^{(k+1)} = u^{(k)} + \operatorname{ReLU}(l - u^{(k)}) - \operatorname{ReLU}(u^{(k)} - l) + \operatorname{ReLU}(\tilde{u}^{(k)} - l) - \operatorname{ReLU}(\tilde{u}^{(k)} - h). \tag{2}$$
In a single residual MLP $z \mapsto z + W_2 \operatorname{ReLU}(W_1 z)$ on $z = [u; q; l; h] \in \mathbb{R}^{4d}$ (with zero biases):
- Rows $1\dots d$ of $W_1$ compute $l - u$ ($2d$ NNZ);
- Rows $d+1\dots 2d$ compute $u - l$ ($2d$ NNZ);
- Rows $2d+1\dots 3d$ compute $(I_d - \eta Q)u - \eta q - l$ ($\operatorname{nnz}(I_d - \eta Q) + 2d$ NNZ);
- Rows $3d+1\dots 4d$ compute $(I_d - \eta Q)u - \eta q - h$ ($\operatorname{nnz}(I_d - \eta Q) + 2d$ NNZ);
- $W_2 \in \mathbb{R}^{4d \times 4d}$ writes $+1, -1, +1, -1$ onto the $u$-slice ($4d$ NNZ).

Summing gives $\operatorname{nnz}(\Phi_{\text{PG}}) = 2\operatorname{nnz}(I_d - \eta Q) + 12d$. By Eq. (2), $u^{(K)} \in [l, h]$ holds identically for every $K \ge 1$.
For contraction, the KKT fixed-point condition of $\min_{u \in [l,h]} f(u)$ is $u^\star = \Pi_{[l,h]}(u^\star - \eta(Q u^\star + q))$. Since $\Pi_{[l,h]}$ is 1-Lipschitz in $\|\cdot\|_2$:
$$\|u^{(k+1)} - u^\star\|_2 = \big\|\Pi_{[l,h]}\big(u^{(k)} - \eta(Q u^{(k)} + q)\big) - \Pi_{[l,h]}\big(u^\star - \eta(Q u^\star + q)\big)\big\|_2 \le \|I_d - \eta Q\|_2 \|u^{(k)} - u^\star\|_2.$$
Because $Q = Q^\top$ has spectrum in $[\mu, L]$, the eigenvalues of $I_d - \eta Q$ lie in $[1 - \eta L, 1 - \eta \mu]$. Setting $\eta = \frac{2}{\mu + L}$ minimizes $\max(|1 - \eta\mu|, |1 - \eta L|)$, yielding $\|I_d - \eta Q\|_2 = \frac{L - \mu}{L + \mu} = \rho_{\text{PG}} < 1$. Induction on $k = 0,\dots,K-1$ yields $\|u^{(K)} - u^\star\|_2 \le \rho_{\text{PG}}^K \|u^{(0)} - u^\star\|_2$. $\square$

---

**Proof of Part 2 (Exact Constrained DPG Compilation, Contraction & KKT Bounds).**

*Step 1 (Exact Zero-Error Compilation & NNZ Count).*
When $Q = \operatorname{diag}(Q_1, \dots, Q_d) \succ 0$, the Lagrangian $\mathcal{L}(u, \lambda) = \sum_{j=1}^d \big(\frac{1}{2} Q_j u_j^2 + (q + A^\top \lambda)_j u_j\big) - \lambda^\top b$ decouples across coordinates $j=1,\dots,d$. Minimizing coordinatewise over $[l_j, h_j]$ yields the exact closed form $u(\lambda) = \Pi_{[l, h]}(-Q^{-1}(q + A^\top \lambda))$.
On residual stream $z = [u; \lambda; q; b; l; h] \in \mathbb{R}^{4d+2m}$, define the weight-tied block $\Phi_{\text{DPG}}$ with two sequential residual ReLU sub-layers:
- **Layer 0 (Dual Ascent)**: Updates only the $\lambda$-slice via
  $$\lambda^{(k+1)} = \lambda^{(k)} - \operatorname{ReLU}(\lambda^{(k)}) + \operatorname{ReLU}(-\lambda^{(k)}) + \operatorname{ReLU}\big(\lambda^{(k)} + \alpha A u^{(k)} - \alpha b\big).$$
  This uses $3m$ ReLUs: $W_1^{(0)}$ has $m$ NNZ (for $\lambda$), $m$ NNZ (for $-\lambda$), and $\operatorname{nnz}(A) + 2m$ NNZ (for $\lambda + \alpha A u - \alpha b$); $W_2^{(0)}$ has $3m$ NNZ. Total Layer 0 NNZ $= \operatorname{nnz}(A) + 7m$. (When $\lambda^{(0)} \ge 0$, $\operatorname{ReLU}(-\lambda^{(k)}) \equiv 0$ by induction, reducing Layer 0 to $2m$ ReLUs and $\operatorname{nnz}(A) + 5m$ NNZ.)
- **Layer 1 (Primal Box Solve)**: Updates only the $u$-slice using the newly updated $\lambda^{(k+1)}$ via Eq. (2) with $\tilde{u} = -Q^{-1} A^\top \lambda^{(k+1)} - Q^{-1} q$. Because $Q^{-1}$ is diagonal, $\operatorname{nnz}(Q^{-1} A^\top) = \operatorname{nnz}(A)$ and $\operatorname{nnz}(Q^{-1}) = d$. Counting $W_1^{(1)}$ ($2d + 2d + (\operatorname{nnz}(A) + 2d) + (\operatorname{nnz}(A) + 2d)$) and $W_2^{(1)}$ ($4d$) gives Layer 1 NNZ $= 2\operatorname{nnz}(A) + 12d$.

Summing both sub-layers yields exact $\operatorname{nnz}(\Phi_{\text{DPG}}) = 3\operatorname{nnz}(A) + 12d + 7m$. (Under A3 with $\operatorname{nnz}(A) \le s_A m$, this is $\le 12d + (3s_A + 7)m = O(d + m)$.) By construction, $\Phi_{\text{DPG}}$ implements Eq. (1) with zero algebraic error over $\mathbb{R}$, ensuring $u^{(K)} = u(\lambda^{(K)}) \in [l, h]$, $\lambda^{(K)} \ge 0$, and $0 \in \nabla_u \mathcal{L}(u^{(K)}, \lambda^{(K)}) + N_{\mathcal{B}}(u^{(K)})$ identically for every $K \ge 1$.

*Step 2 (Dual Smoothness & Primal Recovery Bound).*
Since $\mathcal{L}(\cdot, \lambda)$ is $\mu$-strongly convex on $\mathcal{B}$, $u(\lambda)$ is unique for every $\lambda \in \mathbb{R}^m$. By Danskin's theorem, $\psi(\lambda) = -\mathcal{L}(u(\lambda), \lambda)$ is convex and continuously differentiable with $\nabla \psi(\lambda) = b - A u(\lambda)$.
For any $\lambda_1, \lambda_2 \in \mathbb{R}^m$ with $u_i = u(\lambda_i)$, first-order optimality on $\mathcal{B}$ gives $\langle Q u_1 + q + A^\top \lambda_1, u_2 - u_1 \rangle \ge 0$ and $\langle Q u_2 + q + A^\top \lambda_2, u_1 - u_2 \rangle \ge 0$. Summing and applying Cauchy-Schwarz in the $Q$-norm $\|v\|_Q := \|Q^{1/2} v\|_2$:
$$\|u_1 - u_2\|_Q^2 \le -\langle \lambda_1 - \lambda_2, A(u_1 - u_2) \rangle \le \|A Q^{-1/2}\|_2 \|\lambda_1 - \lambda_2\|_2 \|u_1 - u_2\|_Q,$$
so $\|u_1 - u_2\|_Q \le \|A Q^{-1/2}\|_2 \|\lambda_1 - \lambda_2\|_2$. Consequently:
$$\|\nabla \psi(\lambda_1) - \nabla \psi(\lambda_2)\|_2 = \|A Q^{-1/2} Q^{1/2}(u_1 - u_2)\|_2 \le \|A Q^{-1/2}\|_2^2 \|\lambda_1 - \lambda_2\|_2 = L_d \|\lambda_1 - \lambda_2\|_2,$$
and
$$\|u(\lambda_1) - u(\lambda_2)\|_2 \le \frac{1}{\sqrt{\mu}} \|u_1 - u_2\|_Q \le \frac{\|A Q^{-1/2}\|_2}{\sqrt{\mu}} \|\lambda_1 - \lambda_2\|_2. \tag{3}$$

Next, we relate primal suboptimality directly to dual suboptimality for ANY $\lambda \ge 0$ (even without A4!). By Assumption A2 (Slater's condition), strong duality holds: $\psi^\star = -f(u^\star)$. Since $u(\lambda)$ minimizes the $\mu$-strongly convex function $\mathcal{L}(\cdot, \lambda)$ over $\mathcal{B}$,
$$\mathcal{L}(u^\star, \lambda) \ge \mathcal{L}(u(\lambda), \lambda) + \frac{\mu}{2}\|u(\lambda) - u^\star\|_2^2 = -\psi(\lambda) + \frac{\mu}{2}\|u(\lambda) - u^\star\|_2^2.$$
Because $u^\star$ is feasible ($A u^\star \le b$) and $\lambda \ge 0$, $\lambda^\top(A u^\star - b) \le 0$, hence $\mathcal{L}(u^\star, \lambda) \le f(u^\star) = -\psi^\star$. Combining gives:
$$\|u(\lambda) - u^\star\|_2^2 \le \frac{2}{\mu}\big(\psi(\lambda) - \psi^\star\big) \qquad \forall \lambda \ge 0. \tag{4}$$

*Step 3 (KKT Residual Characterization).*
Since $u^{(K)} = u(\lambda^{(K)}) \in \mathcal{B}$ and $\lambda^{(K)} \ge 0$ satisfy primal stationarity and box/dual feasibility identically, the remaining KKT conditions are primal feasibility $g := A u^{(K)} - b \le 0$ and complementary slackness $\lambda^{(K)\top} g = 0$. Coordinatewise for $\alpha > 0$:
$$\lambda_i = \operatorname{ReLU}(\lambda_i + \alpha g_i) \iff \begin{cases} g_i = 0, & \text{if } \lambda_i > 0, \\ g_i \le 0, & \text{if } \lambda_i = 0, \end{cases}$$
so $r_{\text{KKT}}(u^{(K)}, \lambda^{(K)}) = 0 \iff (u^{(K)}, \lambda^{(K)})$ is an exact KKT pair. Moreover, whenever $g_i > 0$, since $\lambda_i^{(K)} \ge 0$ we have $\operatorname{ReLU}(\lambda_i^{(K)} + \alpha g_i) - \lambda_i^{(K)} = \alpha g_i$, whence $\|[A u^{(K)} - b]_+\|_2 \le r_{\text{KKT}}(u^{(K)}, \lambda^{(K)})$.

*Step 4 (Subcase (a): Full-Row-Rank Regime A4, $\mathcal{B} = \mathbb{R}^d$).*
Here $u(\lambda) = -Q^{-1}(q + A^\top \lambda)$ and $\psi(\lambda) = \frac{1}{2}\lambda^\top (A Q^{-1} A^\top)\lambda + \lambda^\top(A Q^{-1} q + b) + \frac{1}{2}q^\top Q^{-1} q$. Its Hessian $M := A Q^{-1} A^\top$ satisfies $\mu_d I_m \preceq M \preceq L_d I_m$ with $\mu_d = \lambda_{\min}(A Q^{-1} A^\top) \ge \sigma_{\min}(A)^2 / L > 0$. The operator $T(\lambda) := \operatorname{ReLU}(\lambda - \alpha \nabla \psi(\lambda))$ satisfies, for $\alpha = \frac{2}{\mu_d + L_d}$ and all $\lambda, \lambda' \in \mathbb{R}_+^m$:
$$\|T(\lambda) - T(\lambda')\|_2 \le \|(I_m - \alpha M)(\lambda - \lambda')\|_2 \le \frac{L_d - \mu_d}{L_d + \mu_d} \|\lambda - \lambda'\|_2 = \rho_{\text{dual}} \|\lambda - \lambda'\|_2.$$
Applying this to $(\lambda^{(K)}, \lambda^\star)$ yields $\|\lambda^{(K)} - \lambda^\star\|_2 \le \rho_{\text{dual}}^K \|\lambda^{(0)} - \lambda^\star\|_2$; Eq. (3) yields $\|u^{(K)} - u^\star\|_2 \le \frac{\|A Q^{-1/2}\|_2}{\sqrt{\mu}} \rho_{\text{dual}}^K \|\lambda^{(0)} - \lambda^\star\|_2$; and applying it to $(\lambda^{(1)}, \lambda^{(0)})$ gives
$$r_{\text{KKT}}^{(K)} = \frac{1}{\alpha}\|T^K(\lambda^{(1)}) - T^K(\lambda^{(0)})\|_2 \le \rho_{\text{dual}}^K \frac{1}{\alpha}\|\lambda^{(1)} - \lambda^{(0)}\|_2 = \rho_{\text{dual}}^K r_{\text{KKT}}^{(0)}.$$

*Step 5 (Subcase (b): General $m$ and Box $\mathcal{B} = [l, h]$ under A1–A2 only).*
Set $\alpha = 1/L_d$. For any $\lambda \ge 0$, $\lambda^+ = \arg\min_{y \ge 0} \{\langle \nabla \psi(\lambda), y - \lambda \rangle + \frac{L_d}{2}\|y - \lambda\|_2^2\}$. First-order optimality tested at $y = \lambda$ yields $\langle \nabla \psi(\lambda), \lambda^+ - \lambda \rangle \le -L_d \|\lambda^+ - \lambda\|_2^2$. Combining with $L_d$-smoothness gives the strict descent inequality:
$$\psi(\lambda^+) \le \psi(\lambda) - \frac{L_d}{2}\|\lambda^+ - \lambda\|_2^2. \tag{5}$$
In particular, $\psi(\lambda^{(k)})$ is non-increasing, so $\lambda^{(k)} \in \mathcal{S}_0 := \{\lambda \ge 0 : \psi(\lambda) \le \psi(\lambda^{(0)})\}$ for all $k \ge 0$. By Slater's point $\tilde{u} \in \mathcal{B}$ ($A\tilde{u} \le b - \gamma \mathbf{1}_m$),
$$-\psi(\lambda) = \min_{u \in \mathcal{B}} \mathcal{L}(u, \lambda) \le f(\tilde{u}) + \lambda^\top(A\tilde{u} - b) \le f(\tilde{u}) - \gamma \|\lambda\|_1 \implies \|\lambda\|_1 \le \frac{f(\tilde{u}) + \psi(\lambda^{(0)})}{\gamma},$$
so $\mathcal{S}_0$ is compact.
From optimality of $\lambda^+$ tested at $y = \lambda^\star \in \Lambda^\star$ (nearest to $\lambda^{(0)}$), convexity and $L_d$-smoothness yield $\psi(\lambda^{(k+1)}) - \psi^\star \le \frac{L_d}{2}(\|\lambda^{(k)} - \lambda^\star\|_2^2 - \|\lambda^{(k+1)} - \lambda^\star\|_2^2)$; telescoping over $k=0,\dots,K-1$ yields the unconditional rate $\psi(\lambda^{(K)}) - \psi^\star \le \frac{L_d \operatorname{dist}(\lambda^{(0)}, \Lambda^\star)^2}{2K}$.

Furthermore, because $u(\lambda) = \Pi_{[l,h]}(-Q^{-1}(q + A^\top \lambda))$ is continuous piecewise-affine on finitely many polyhedral pieces, $\psi(\lambda) = -f(u(\lambda)) - \lambda^\top(A u(\lambda) - b)$ is a convex piecewise-quadratic function on the compact polyhedral set $\mathcal{S}_0 \subseteq \mathbb{R}_+^m$. By Hoffman's polyhedral error bound for convex piecewise-quadratic optimization (Luo & Tseng 1992; Li 2013), there exists $\mu_{\text{eff}} > 0$ such that
$$\psi(\lambda) - \psi^\star \ge \frac{\mu_{\text{eff}}}{2}\operatorname{dist}(\lambda, \Lambda^\star)^2 \qquad \forall \lambda \in \mathcal{S}_0. \tag{6}$$
For any $\lambda \in \mathcal{S}_0$, let $\bar{\lambda} = \Pi_{\Lambda^\star}(\lambda) \in \Lambda^\star$ and test $y = (1 - \theta)\lambda + \theta \bar{\lambda} \in \mathbb{R}_+^m$ ($\theta \in [0, 1]$) in the variational definition of $\lambda^+$:
$$\begin{aligned}
\psi(\lambda^+) &\le \psi(\lambda) + \langle \nabla \psi(\lambda), \lambda^+ - \lambda \rangle + \frac{L_d}{2}\|\lambda^+ - \lambda\|_2^2 \\
&\le \psi(\lambda) + \theta \langle \nabla \psi(\lambda), \bar{\lambda} - \lambda \rangle + \frac{L_d \theta^2}{2}\|\bar{\lambda} - \lambda\|_2^2 \\
&\le (1 - \theta)\psi(\lambda) + \theta \psi^\star + \frac{L_d \theta^2}{2} \operatorname{dist}(\lambda, \Lambda^\star)^2.
\end{aligned}$$
Subtracting $\psi^\star$ and substituting Eq. (6) gives:
$$\psi(\lambda^+) - \psi^\star \le \left(1 - \theta + \frac{L_d}{\mu_{\text{eff}}} \theta^2\right)\big(\psi(\lambda) - \psi^\star\big).$$
Choosing $\theta = \min\big(1, \frac{\mu_{\text{eff}}}{2 L_d}\big) \in (0, 1]$ minimizes the bracket, yielding $\psi(\lambda^+) - \psi^\star \le \rho_{\text{QFG}}(\psi(\lambda) - \psi^\star)$ with $\rho_{\text{QFG}} = 1 - \frac{\mu_{\text{eff}}}{4 L_d}$ if $\mu_{\text{eff}} \le 2 L_d$ and $\rho_{\text{QFG}} = \frac{L_d}{\mu_{\text{eff}}}$ if $\mu_{\text{eff}} > 2 L_d$ (strictly $< 1$ in both cases). Induction yields $\psi(\lambda^{(K)}) - \psi^\star \le \rho_{\text{QFG}}^K (\psi(\lambda^{(0)}) - \psi^\star)$. Finally, Eq. (4) gives the primal bound $\|u^{(K)} - u^\star\|_2 \le \sqrt{\frac{2}{\mu}(\psi(\lambda^{(0)}) - \psi^\star)}\,\rho_{\text{QFG}}^{K/2}$, and Eq. (5) gives
$$r_{\text{KKT}}^{(K)} = L_d \|\lambda^{(K+1)} - \lambda^{(K)}\|_2 \le \sqrt{2 L_d \big(\psi(\lambda^{(K)}) - \psi(\lambda^{(K+1)})\big)} \le \sqrt{2 L_d \big(\psi(\lambda^{(0)}) - \psi^\star\big)}\,\rho_{\text{QFG}}^{K/2}.$$

*Step 6 (Proof of Part 3 — Elliptic Friction Cone).*
For any $(u_x, u_y, u_n) \in \mathcal{K}^{(p)}$, write $(u_x/\mu_x, u_y/\mu_y) = r (\cos\phi, \sin\phi)$ with $r \ge 0$. There exists $j \in \{0,\dots,p-1\}$ such that $|\phi - \frac{2\pi j}{p}| \le \frac{\pi}{p}$, hence $\cos(\phi - \frac{2\pi j}{p}) \ge \cos(\frac{\pi}{p})$. Since $u \in \mathcal{K}^{(p)}$,
$$r \cos\!\left(\frac{\pi}{p}\right) \le r \cos\!\left(\phi - \frac{2\pi j}{p}\right) = \cos\!\left(\frac{2\pi j}{p}\right)\frac{u_x}{\mu_x} + \sin\!\left(\frac{2\pi j}{p}\right)\frac{u_y}{\mu_y} \le \cos\!\left(\frac{\pi}{p}\right) u_n \implies r \le u_n,$$
so $\mathcal{K}^{(p)} \subseteq \mathcal{K}_{\mu_x, \mu_y}$ (zero violation). Conversely, every $u \in \mathcal{K}_{\mu_x, \mu_y}$ with $r \le \cos(\frac{\pi}{p}) u_n$ satisfies all $p$ facets, giving tightness gap $1 - \cos(\frac{\pi}{p}) = 2\sin^2(\frac{\pi}{2p}) \le \frac{\pi^2}{2p^2}$. Each row has $3$ nonzeros, so $\operatorname{nnz}(A_{\text{cone}}) = 3p$.

*Step 7 (Subcase (c): over-relaxed ADMM).*
Let $R_{\mathcal{C}} = 2\Pi_{\mathcal{C}} - I$. Since $z^k - y^k = 2\Pi_{\mathcal{C}}(v^k) - v^k = R_{\mathcal{C}} v^k$, define $N(p) := E \arg\min_u \{f(u) + \frac{\rho}{2}\|E u - p\|_2^2\}$. This $N$ is affine with linear part $\rho E (Q + \rho E^\top E)^{-1} E^\top$, symmetric with eigenvalues in $[0, 1)$, hence firmly nonexpansive, and $R_N = 2N - I$ is nonexpansive. Substituting into (1c),
$$v^{k+1} = v^k + \alpha_r\big(N(R_{\mathcal{C}} v^k) - \Pi_{\mathcal{C}}(v^k)\big) = \big(1 - \tfrac{\alpha_r}{2}\big) v^k + \tfrac{\alpha_r}{2} R_N R_{\mathcal{C}} v^k =: S v^k,$$
so $S$ is $\theta$-averaged with $\theta = \alpha_r / 2 < 1$ (Douglas–Rachford on the dual; Eckstein & Bertsekas 1992, Boyd et al. 2011, Giselsson & Boyd 2017). Fixed points exist by A2, and each one gives the KKT pair of (P). Averagedness yields $\|v^{k+1} - v^\star\|_2^2 \le \|v^k - v^\star\|_2^2 - \frac{1 - \theta}{\theta}\|v^{k+1} - v^k\|_2^2$. Summing over $k = 1, \dots, K$ and using that $\|v^{k+1} - v^k\|_2$ is non-increasing ($S$ is nonexpansive) gives $K \|v^{K+1} - v^K\|_2^2 \le \frac{\theta}{1 - \theta}\|v^1 - v^\star\|_2^2$, the residual bound. Write $\Delta = v^{K+1} - v^K = \alpha_r (E u^{K+1} - z^K)$. Its two blocks give $z^K_{\text{box}} = u^{K+1} - \Delta_{\text{box}}/\alpha_r$ and $z^K_{\text{ineq}} = A u^{K+1} - \Delta_{\text{ineq}}/\alpha_r \le b$, hence $A z^K_{\text{box}} - b \le A z^K_{\text{box}} - z^K_{\text{ineq}} = (\Delta_{\text{ineq}} - A \Delta_{\text{box}})/\alpha_r$ componentwise. Taking positive parts gives the first claim of (1d), and $\|[-A \; I_m]\|_2 \le \sqrt{1 + \|A\|_2^2}$ with the residual bound gives the second. Linear convergence results for ADMM that assume a surjective constraint map (Giselsson & Boyd 2017) do not apply, because $E$ has more rows than columns. Since $S$ is piecewise affine, Robinson's error bound $\operatorname{dist}(v, \operatorname{Fix} S) \le \kappa_R \|v - S v\|_2$ holds on bounded sets, which gives linear convergence with factor $\sqrt{1 - (1 - \theta)/(\theta \kappa_R^2)}$ for an uncomputed $\kappa_R$. $\square$

**Remark 1.2 (Non-Diagonal Sparse $Q$ via Preconditioned Primal-Dual / PDHG without Inversion).**
When $Q$ is non-diagonal sparse ($\operatorname{nnz}(Q) \le s_Q d$) so $Q^{-1}$ may be dense, replacing Eq. (1) by Condat-Vũ / linearized ADMM primal-dual splitting:
$$u^{(k+1)} = \Pi_{[l,h]}\!\big(u^{(k)} - \tau(Q u^{(k)} + q + A^\top \lambda^{(k)})\big), \qquad \lambda^{(k+1)} = \operatorname{ReLU}\!\big(\lambda^{(k)} + \sigma(A(2u^{(k+1)} - u^{(k)}) - b)\big),$$
requires **zero matrix inversion**, compiles identically into a 2-sublayer weight-tied ReLU block with $\operatorname{nnz} = 2\operatorname{nnz}(I_d - \tau Q) + 4\operatorname{nnz}(A) + 12d + 7m = O(\operatorname{nnz}(Q) + \operatorname{nnz}(A) + d + m) \stackrel{\text{A3}}{=} O(d + m)$, and converges linearly for $\tau \sigma \|A\|_2^2 + \frac{\tau L}{2} < 1$ under A1–A2.

---

## 2. Theorem 2 — Minimal Parameter / NNZ Complexity Bound & Architectural Separation from Depth-2 and Smooth Policies

### Statement

**Theorem 2 (Minimal NNZ Complexity $\Theta(d + m)$ & Architectural Separation from Depth-2 and Smooth Policies).**
*This theorem compares function classes. It holds however the weights are found, and it says nothing about gradient descent on a looped ReLU network.*

1. **(Matching $\Omega(d + m)$ Lower Bound and $O(d + m)$ Upper Bound):**
   Consider the class of parametric strongly convex QPs (P) with control dimension $d \ge 1$ and $m \ge 1$ irredundant $s_A$-sparse linear inequality constraints ($\operatorname{nnz}(A) \le s_A m$, $s_A = O(1)$, diagonal $Q \succ 0$ satisfying A1), parameterized online by $(q, b) \in \mathcal{D} \subset \mathbb{R}^{d+m}$ where $\mathcal{D}$ contains an open ball of radius $r > 0$ around an unconstrained feasible point and around $m$ single-active-constraint interior boundary points. Let $f_\Theta : \mathbb{R}^{d+m} \to \mathbb{R}^d$ be **any** neural architecture (feedforward, recurrent, or weight-tied looped of arbitrary finite depth/loops $K$ and arbitrary activations) achieving uniform optimality $\sup_{(q,b)\in\mathcal{D}} \|f_\Theta(q,b) - u^\star(q,b)\|_2 \le \epsilon$.
   - **Lower Bound**: For every $\epsilon < \epsilon_0 := r \min\!\big(\frac{1}{L},\, \min_i \frac{\|Q^{-1} a_i\|_2}{a_i^\top Q^{-1} a_i}\big)$, any such network must satisfy
     $$\operatorname{nnz}(\Theta) \;\ge\; d + m \;=\; \Omega(d + m)$$
     (and $\operatorname{nnz}(\Theta) \ge 2d + m$ for any layered architecture without direct input-to-output skip edges). Moreover, even when $(Q, b)$ are held fixed and encoded inside $\Theta$ (mapping $q \in \mathbb{R}^d \mapsto u^\star(q)$), any fixed-topology locally Lipschitz architecture capable of zero-error compilation across an open neighborhood of diagonal costs $Q$ and irredundant constraint offsets $b$ requires $\operatorname{nnz}(\Theta) \ge d + m$ by Hausdorff dimension invariance.
   - **Matching Constructive Upper Bound**: By Theorem 1, weight-tied analytical WSP compilation achieves $\sup_{(q,b)\in\mathcal{D}} \|f_{\Theta_{\text{WSP}}}^{(K)}(q,b) - u^\star(q,b)\|_2 \le \epsilon$ with $\operatorname{nnz}(\Theta_{\text{WSP}}) = O(d + m)$ (strictly independent of $\epsilon$) using $K = O(\log(1/\epsilon))$ loops (with the instance constant of Theorem 1; not computable when $m > d$).

2. **(Formal Separation I — Exponential Depth-2 Width Blow-Up Near Coupled Active-Set Manifolds):**
   Consider the strongly convex coupled box QP on $\mathbb{R}^d$ ($d \ge 2$, $m = 2d$ constraints, $\gamma > 0$):
   $$u^\star(q) \;=\; \arg\min_{u \in [-1, 1]^d} \; \frac{1}{2}\|u\|_2^2 + \frac{\gamma}{2}\!\left(\sum_{j=1}^d u_j\right)^{\!2} + q^\top u. \tag{7}$$
   - **WSP Looped Upper Bound**: Using one global sum register $s = \mathbf{1}^\top u$ (identical in structure to `LoopedWSC`'s Global token), analytical WSP compiles exact Projected Gradient ($\eta = \frac{2}{2+\gamma d}$, $\rho = \frac{\gamma d}{2+\gamma d} < 1$) into a weight-tied looped ReLU network of **exact $\operatorname{nnz}(\Theta_{\text{WSP}}) = 18d + 6 = O(d)$**, achieving $\epsilon$-optimality in $K = \lceil \frac{\log(\|u^{(0)} - u^\star\|_2 / \epsilon)}{\log(1/\rho)} \rceil$ loops.
   - **Fixed-Depth ReLU Lower Bound**: The exact optimal control law $u^\star(q)$ possesses at least $d \cdot 2^{d-1}$ full-dimensional $(d-1)$-dimensional active-set switching facets with **pairwise non-collinear** unit normals and strictly positive Jacobian jumps $\|\Delta J(\mathcal{F}, i)\|_2 \ge \frac{1}{1+\gamma}$. Consequently, **every** depth-2 feedforward ReLU network $f(q) = W_2 \operatorname{ReLU}(W_1 q + b_1) + b_2$ with width $W < d \cdot 2^{d-1}$ leaves at least one switching facet uncovered on an open patch and therefore incurs a strictly positive $L_\infty$ error $\sup_q \|f(q) - u^\star(q)\|_2 > 0$; exact representation requires width $W \ge d \cdot 2^{d-1} = \Omega(d \cdot 2^d)$. The comparison is exact representation (depth 2) against $\epsilon$-optimality ($18d + 6$ weights, $K$ loops). No width bound as a function of $\epsilon$ is claimed for depth-2 networks, and the bound does not extend to deeper ones.

3. **(Formal Separation II — Universal Smooth-Policy Kink Violation Lower Bound):**
   Let $\mathcal{M}_i = \{x : a_i^\top u_{\text{unc}}^\star(x) = b_i\}$ be any active-set switching manifold across which the exact optimal law $u^\star$ has normal slope jump $\Delta s_i > 0$ (e.g., $\Delta s_i = 1$ for Euclidean projection onto a CBF half-space $a_i^\top u \le b_i$). Then **any** $C^2$-smooth neural policy $f_\Theta$ (such as $\tanh$/SiLU/GELU MLPs/GRUs; ReLU networks are not covered) with curvature bound $\|D^2_\nu f_\Theta\|_\infty \le M_2$ in a $\delta$-tubular neighborhood of $\mathcal{M}_i$ ($\delta \ge \frac{\Delta s_i}{2 M_2}$) suffers the **exact sharp worst-case error lower bound**:
   $$\sup_{|t| \le \delta} \|f_\Theta(x_0 + t\nu) - u^\star(x_0 + t\nu)\|_2 \;\ge\; \frac{\Delta s_i^2}{16 M_2}. \tag{8}$$
   Hence any smooth policy either suffers irreducible boundary/optimality violation $\Omega(\Delta s_i^2/M_2)$ (forcing either safety violation $a_i^\top f_\Theta > b_i$ or suboptimality) or must drive weight norms to $M_2 \ge \frac{\Delta s_i^2}{16\epsilon} \to \infty$ as $\epsilon \to 0$.

**Remark 2.1 (What gradient descent does here — measurements, not a theorem).** An earlier version listed "dead-ReLU basins" as a separation from GD, demonstrated with a bias range chosen to produce dead units. That claim is withdrawn. Measured with PyTorch's default initialization instead (`theory/looped_gd_control.py`):
- *Dead units depend on layer shape.* On $[-1, 1]^n$, 25.5% of units start dead in a 1-input, 2-unit layer, 8.4% with 2 inputs and 16 units, and 0.0% with 8 inputs and 32 units. Dead units therefore do not explain the errors of the benchmark baselines.
- *Small networks do get stuck.* Two ReLUs represent $\operatorname{clip}(x, -\frac12, \frac12)$ exactly, yet Adam finds that solution in at most 1 of 20 seeds. About half of the failures (9 of 19 at the higher learning rate) start without any dead unit.
- *GD on the compiled architecture.* On Eq. (7) with $d = 4$ and $K = 12$ (5 seeds, 3 learning rates chosen on validation data, 4,000 Adam steps), the compiled weights reach RMSE $1.1\times10^{-4}$ with 78 nonzeros. The same loop trained with all 376 weights free reaches 0.011–0.048. Trained inside the compiled sparsity pattern it reaches 0.26–1.13. So GD does learn the loop when over-parameterized, at about 100 times the error or more; finding the *sparse* solution is what it struggles with. A larger budget may narrow the gap.

---

### Complete Proof of Theorem 2

**Proof of Part 1 (Tight $\Theta(d+m)$ NNZ Bounds).**
- *Coordinate sensitivity lower bound*: Let $(q_0, b_0) \in \mathcal{D}$ be the center of an $r$-ball in the unconstrained region where $A u^\star(q, b) < b$ and $l < u^\star(q, b) < h$. Perturbing coordinate $q_j$ by $\pm r$ shifts $u^\star_j = -q_j / Q_{jj}$ by $\mp r / Q_{jj}$, so the variation of $u^\star$ across the segment is $2r / Q_{jj} \ge 2r / L$. If input coordinate $q_j$ had zero outgoing nonzero weights in $\Theta$, then $f_\Theta$ would be constant along $q_j$, incurring worst-case error $\ge \frac{1}{2}(2r / L) = r / L > \epsilon_0 > \epsilon$ — contradiction. Hence every $q_j$ ($j=1,\dots,d$) must connect to at least 1 nonzero weight.
  Similarly, let $(q_i, b_i) \in \mathcal{D}$ be the center of an $r$-ball where constraint $i$ alone is strictly active ($a_i^\top u^\star = b_i$, $\lambda_i^\star > 0$, all other constraints inactive). By KKT, $u^\star(q_i, b_i - \Delta b_i e_i) - u^\star(q_i, b_i) = -\Delta b_i \frac{Q^{-1} a_i}{a_i^\top Q^{-1} a_i}$, which has $\ell_2$-norm $|\Delta b_i| \frac{\|Q^{-1} a_i\|_2}{a_i^\top Q^{-1} a_i} \ge \frac{|\Delta b_i|}{\|a_i\|_2}$ (by Cauchy-Schwarz, $a_i^\top Q^{-1} a_i \le \|a_i\|_2 \|Q^{-1} a_i\|_2$). With $\epsilon_0 := r \min\!\big(\frac{1}{L},\, \min_i \frac{\|Q^{-1} a_i\|_2}{a_i^\top Q^{-1} a_i}\big)$, perturbing $b_i$ by $\pm r$ changes $u^\star$ by $2r \frac{\|Q^{-1} a_i\|_2}{a_i^\top Q^{-1} a_i} \ge 2\epsilon_0 > 2\epsilon$, forcing worst-case error $\ge \epsilon_0 > \epsilon$ whenever $b_i$ has zero outgoing weights. Hence every $b_i$ ($i=1,\dots,m$) must have at least 1 nonzero outgoing weight. Since the $d + m$ input columns are disjoint, $\operatorname{nnz}(\Theta) \ge d + m$. (If input and output layers are disjoint, each of the $d$ output coordinates requires $\ge 1$ incoming weight, giving $\operatorname{nnz}(\Theta) \ge 2d + m$.)
- *Fixed-parameter Hausdorff dimension lower bound*: For fixed topology with $P = \operatorname{nnz}(\Theta)$ nonzero real weights, the parameter-to-function map $\Psi : \mathbb{R}^P \to C(\mathcal{D}, \mathbb{R}^d)$ of a ReLU/piecewise-smooth network is locally Lipschitz on bounded domains, so its image $\Psi(\mathbb{R}^P)$ is a countable union of Lipschitz images of compact cubes in $\mathbb{R}^P$ and therefore has Hausdorff dimension at most $P$. Meanwhile, $(Q_1,\dots,Q_d, b_1,\dots,b_m) \mapsto u^\star(\cdot; Q, b)$ is a bi-Lipschitz embedding of an open $(d+m)$-ball $U \subset \mathbb{R}^{d+m}$ into $C(\mathcal{D}, \mathbb{R}^d)$ (since $Q_{jj}$ is recovered from the interior Jacobian $-\partial u^\star_j / \partial q_j = Q_{jj}^{-1}$ and $b_i$ from the switching facet hyperplane $-a_i^\top Q^{-1} q = b_i$), which has Hausdorff dimension $d + m$. Containment of this image in $\Psi(\mathbb{R}^P)$ therefore forces $P \ge d + m$.
- *Upper bound*: Direct from Theorem 1, Part 2. $\square$

**Proof of Part 2 (Exponential Depth-2 Width Blow-Up on Eq. (7)).**
Let $Q = I_d + \gamma \mathbf{1}_d \mathbf{1}_d^\top$ ($\gamma > 0$), with eigenvalues $\mu = 1$ (multiplicity $d-1$) and $L = 1 + \gamma d$ (multiplicity $1$).
- *WSP upper bound*: On residual stream $z = [u; q; s] \in \mathbb{R}^{2d+1}$, Sub-layer 0 updates the global sum register $s \leftarrow \sum_{j=1}^d u_j$ via $s^{(k+1)} = s^{(k)} - \operatorname{ReLU}(s^{(k)}) + \operatorname{ReLU}(-s^{(k)}) + \operatorname{ReLU}(\mathbf{1}^\top u^{(k)}) - \operatorname{ReLU}(-\mathbf{1}^\top u^{(k)})$ ($4$ ReLUs: $2d + 2$ NNZ in $W_1$, $4$ NNZ in $W_2$, total $2d + 6$ NNZ). Sub-layer 1 executes exact Projected Gradient $\tilde{u}_j = (1-\eta)u_j - \eta\gamma s - \eta q_j$ with $\eta = \frac{2}{2+\gamma d}$ via Eq. (2) on $l = -\mathbf{1}, h = +\mathbf{1}$ ($4d$ ReLUs: $2d$ for $-1-u$, $2d$ for $u+1$, $4d$ for $\tilde{u}+1$, $4d$ for $\tilde{u}-1$, and $4d$ in $W_2$, total $16d$ NNZ). Grand total: $\operatorname{nnz}(\Theta_{\text{WSP}}) = 18d + 6$. By Theorem 1 Part 1, $\|u^{(K)} - u^\star\|_2 \le \rho^K \|u^{(0)} - u^\star\|_2$ with $\rho = \frac{\gamma d}{2 + \gamma d} < 1$.
- *Exponential active-set facet construction*: Fix any subset $\mathcal{F} \subseteq \{1,\dots,d\}$ and any coordinate $i \in \mathcal{F}$. There are $\sum_{k=1}^d k \binom{d}{k} = d \cdot 2^{d-1}$ such pairs $(\mathcal{F}, i)$. Let $\mathcal{I}_+ := \{1,\dots,d\} \setminus \mathcal{F}$, and construct the explicit KKT point:
  $$u_j^\star = \begin{cases} 1, & j \in \mathcal{I}_+ \cup \{i\}, \\ 0, & j \in \mathcal{F} \setminus \{i\}, \end{cases} \qquad \lambda_j^+ = \begin{cases} 1, & j \in \mathcal{I}_+, \\ 0, & j \in \mathcal{F}, \end{cases} \qquad \lambda^- = \mathbf{0}, \qquad q^{(\mathcal{F}, i)} := -(Q u^\star + \lambda^+).$$
  This triple $(u^\star, \lambda^+, \lambda^-)$ satisfies all KKT conditions for Eq. (7) at $q = q^{(\mathcal{F}, i)}$, with strict complementarity at every coordinate $j \neq i$ ($\lambda_j^+ = 1 > 0$ on $\mathcal{I}_+$, $u_j^\star = 0 \in (-1, 1)$ on $\mathcal{F} \setminus \{i\}$) and boundary transition ($u_i^\star = 1, \lambda_i^+ = 0$) at coordinate $i$.
  By continuity of the unique primal-dual solution in $q$, there exists $\delta > 0$ (explicitly $\delta = \frac{1}{2(1+\gamma d)}$ suffices) such that throughout the open ball $B_\delta(q^{(\mathcal{F}, i)})$, every $j \in \mathcal{I}_+$ stays strictly active ($u_j^\star \equiv 1$) and every $j \in \mathcal{F} \setminus \{i\}$ stays strictly free ($u_j^\star \in (-1, 1)$). Solving the reduced system on $\mathcal{F}$ (of size $k = |\mathcal{F}|$) using Sherman-Morrison $Q_{\mathcal{F}}^{-1} = I_{\mathcal{F}} - \frac{\gamma}{1 + \gamma k}\mathbf{1}_{\mathcal{F}} \mathbf{1}_{\mathcal{F}}^\top$, coordinate $i$ is free ($u_i^\star < 1$) on the half-ball $\{q' \in B_\delta : n(\mathcal{F}, i)^\top (q' - q^{(\mathcal{F}, i)}) > 0\}$ and saturated ($u_i^\star = 1$) on the complementary half-ball, where the switching hyperplane normal is:
  $$n(\mathcal{F}, i) := Q_{\mathcal{F}}^{-1} e_i = e_i - \frac{\gamma}{1 + \gamma k}\mathbf{1}_{\mathcal{F}} \in \mathbb{R}^d.$$
  Across this $(d-1)$-dimensional open facet $F_{\mathcal{F}, i} := B_\delta(q^{(\mathcal{F}, i)}) \cap \{q' : n(\mathcal{F}, i)^\top (q' - q^{(\mathcal{F}, i)}) = 0\}$, the Jacobian jumps by the exact rank-1 Schur-complement downdate:
  $$\Delta J(\mathcal{F}, i) := J_{\mathcal{F}\setminus\{i\}} - J_{\mathcal{F}} = \frac{(Q_{\mathcal{F}}^{-1} e_i)(Q_{\mathcal{F}}^{-1} e_i)^\top}{e_i^\top Q_{\mathcal{F}}^{-1} e_i} = \frac{1 + \gamma k}{1 + \gamma(k-1)} \, n(\mathcal{F}, i) n(\mathcal{F}, i)^\top,$$
  whose spectral norm satisfies
  $$\|\Delta J(\mathcal{F}, i)\|_2 = \frac{1 + \gamma k}{1 + \gamma(k-1)}\|n(\mathcal{F}, i)\|_2^2 \ge \frac{1 + \gamma k}{1 + \gamma(k-1)}\left(\frac{1 + \gamma(k-1)}{1 + \gamma k}\right)^2 = \frac{1 + \gamma(k-1)}{1 + \gamma k} \ge \frac{1}{1 + \gamma} > 0.$$
- *Pairwise non-collinearity of all $d \cdot 2^{d-1}$ normals*: For every $(\mathcal{F}, i)$, $\operatorname{supp}(n(\mathcal{F}, i)) = \mathcal{F}$ (since $\frac{\gamma}{1+\gamma k} > 0$ and $1 - \frac{\gamma}{1+\gamma k} = \frac{1+\gamma(k-1)}{1+\gamma k} > 0$). Thus $n(\mathcal{F}_1, i_1) \parallel n(\mathcal{F}_2, i_2) \implies \mathcal{F}_1 = \mathcal{F}_2 =: \mathcal{F}$. If $|\mathcal{F}| \ge 2$ and $i_1 \neq i_2 \in \mathcal{F}$, the ratio of entries $(i_1, i_2)$ is $-\frac{1+\gamma(k-1)}{\gamma} < -1$ for $n(\mathcal{F}, i_1)$ versus $-\frac{\gamma}{1+\gamma(k-1)} \in (-1, 0)$ for $n(\mathcal{F}, i_2)$, so they are never collinear.
- *Depth-2 width lower bound*: The non-differentiable locus of any depth-2 ReLU network $f(q) = W_2 \operatorname{ReLU}(W_1 q + b_1) + b_2$ of width $W$ is contained in the union $\mathcal{H} = \bigcup_{r=1}^W H_r$ of at most $W$ affine hyperplanes. Because any single hyperplane $H_r$ can contain at most one of the $d \cdot 2^{d-1}$ pairwise non-parallel open facets $F_{\mathcal{F}, i}$ (two non-parallel hyperplanes intersect in codimension 2, which has empty interior inside a $(d-1)$-dimensional open facet), whenever $W < d \cdot 2^{d-1}$ there exists at least one facet $F_{\mathcal{F}, i}$ not contained in any $H_r$. Then $F_{\mathcal{F}, i} \setminus \mathcal{H}$ is a nonempty open subset of $F_{\mathcal{F}, i}$, so there exists $q_0 \in F_{\mathcal{F}, i} \setminus \mathcal{H}$ and $\delta' > 0$ such that $B_{\delta'}(q_0) \cap \mathcal{H} = \emptyset$. On $B_{\delta'}(q_0)$, $f$ is strictly affine whereas $u^\star$ has a kink of slope jump $\ge \frac{1}{1+\gamma}$ across $F_{\mathcal{F}, i}$, forcing $\sup_{B_{\delta'}(q_0)} \|f - u^\star\|_2 > 0$. Thus exact representation requires $W \ge d \cdot 2^{d-1}$. $\square$

**Proof of Part 3 (Exact Sharp $C^2$ Kink Error Bound $\frac{\Delta s_i^2}{16 M_2}$).**
Fix $x_0 \in \mathcal{M}_i$ and unit normal $\nu$ across $\mathcal{M}_i$. Let $v \in \mathbb{R}^d$ be the unit vector aligned with the directional slope jump $\partial_\nu^+ u^\star(x_0) - \partial_\nu^- u^\star(x_0) = -\Delta s_i v$ (with $\Delta s_i > 0$), and define scalar slices $\phi^\star(t) := v^\top u^\star(x_0 + t\nu)$ and $\phi_\Theta(t) := v^\top f_\Theta(x_0 + t\nu)$ for $t \in [-\delta, \delta]$. On $[-\delta, \delta]$, $\phi^\star$ is piecewise affine with $\phi^\star(t) = c_0 + s_- t$ for $t \le 0$ and $\phi^\star(t) = c_0 + (s_- - \Delta s_i) t$ for $t \ge 0$, so for any $h \in (0, \delta]$:
$$\phi^\star(h) - 2\phi^\star(0) + \phi^\star(-h) = -\Delta s_i \, h.$$
Meanwhile, since $\phi_\Theta \in C^2([-\delta, \delta])$ with $|\phi_\Theta''(t)| \le \|D_\nu^2 f_\Theta(x_0 + t\nu)\|_2 \le M_2$, the second-order Taylor remainder theorem gives $\xi \in (-h, h)$ such that $|\phi_\Theta(h) - 2\phi_\Theta(0) + \phi_\Theta(-h)| = h^2 |\phi_\Theta''(\xi)| \le M_2 h^2$. Setting $\epsilon := \sup_{|t|\le\delta} \|f_\Theta(x_0 + t\nu) - u^\star(x_0 + t\nu)\|_2 \ge \sup_{|t|\le\delta} |\phi_\Theta(t) - \phi^\star(t)|$, the triangle inequality gives:
$$\Delta s_i \, h = |\phi^\star(h) - 2\phi^\star(0) + \phi^\star(-h)| \le |\phi_\Theta(h) - 2\phi_\Theta(0) + \phi_\Theta(-h)| + 4\epsilon \le M_2 h^2 + 4\epsilon.$$
Hence $\epsilon \ge \frac{\Delta s_i h - M_2 h^2}{4}$ for every $h \in (0, \delta]$. For $\delta \ge \frac{\Delta s_i}{2 M_2}$, maximizing over $h$ at $h^\star = \frac{\Delta s_i}{2 M_2} \in (0, \delta]$ yields the sharp lower bound:
$$\epsilon \;\ge\; \frac{\Delta s_i^2}{16 M_2}.$$
Sharpness is achieved identically by the quadratic spline $\phi(t) = c_0 + s_- t - \frac{M_2}{2}(t + h^\star)^2 + \frac{\Delta s_i^2}{16 M_2}$ on $[-h^\star, h^\star]$ (extended affinely outside $[-h^\star, h^\star]$), which has $\phi''(t) = -M_2$ on $[-h^\star, h^\star]$ and attains exact error $\pm \frac{\Delta s_i^2}{16 M_2}$ at $t \in \{-h^\star, 0, +h^\star\}$. $\square$

---

## 3. Theorem 3 — Sound Pre-Deployment Certification Complexity

### Statement

**Theorem 3 (Sound Pre-Deployment Certification Complexity & 0% False-Safe Guarantee).**
Let $\Theta_{\text{WSP}}$ be a $K$-loop compiled sparse WSP controller (Theorem 1) with $d$ controls, $m$ $s_A$-sparse constraints (A3), and optional hybrid GRU state, evaluated over a continuous input perturbation hyper-box $\mathcal{B}_x = [x_{\text{lo}}, x_{\text{hi}}] \subset \mathbb{R}^{n_x}$ against a continuous safety specification $g_{\text{safe}}(x, f_{\Theta_{\text{WSP}}}^{(K)}(x)) \le 0$ (e.g., contact pressure $P(x, F) - 147.13\,\text{kPa} \le 0$ or CBF barrier $-h_{\text{CBF}}(x, u) \le 0$).

1. **(100% Soundness / 0% False-Safe Rate):**
   Circuit-Aware Symbolic IBP — applying exact split-sign affine propagation $y_{\text{lo}} = W_+ x_{\text{lo}} + W_- x_{\text{hi}} + b$, $y_{\text{hi}} = W_+ x_{\text{hi}} + W_- x_{\text{lo}} + b$, exact GRU convex-blend endpoint bounds (step 3 of the proof), and exact algebraic image substitution for template-verified 2-ReLU zeroing ($\equiv [0, 0]$) and 2-ReLU box projection ($\equiv [\operatorname{clip}(\tilde{u}_{\text{lo}}, l_{\text{lo}}, h_{\text{lo}}),\, \operatorname{clip}(\tilde{u}_{\text{hi}}, l_{\text{hi}}, h_{\text{hi}})]$) — satisfies the universal inclusion property:
   $$\big\{f_{\Theta_{\text{WSP}}}^{(K)}(x) : x \in \mathcal{B}\big\} \;\subseteq\; \big[\underline{u}(\mathcal{B}),\, \overline{u}(\mathcal{B})\big] \qquad \forall \mathcal{B} \subseteq \mathcal{B}_x.$$
   Consequently, whenever adaptive Branch-and-Bound (BaB) terminates with $\overline{g}(\mathcal{B}_j) \le 0$ on every leaf box $\mathcal{B}_j$ of a partition $\bigcup_j \mathcal{B}_j = \mathcal{B}_x$, safety $\sup_{x \in \mathcal{B}_x} g_{\text{safe}}(x, f_{\Theta_{\text{WSP}}}^{(K)}(x)) \le 0$ holds with **0% false-safe rate**.

2. **(Elimination of $2^K$ Looped Wrapping & Linear $O(K(d+m))$ Per-Pass Cost):**
   - **Naive Monolithic Looped IBP**: Treating residual 2-ReLU zeroing $v - \operatorname{ReLU}(v) + \operatorname{ReLU}(-v)$ as independent interval branches maps $[v_{\text{lo}}, v_{\text{hi}}]$ of width $w$ to $[v_{\text{lo}} - v_{\text{hi}}, v_{\text{hi}} - v_{\text{lo}}]$ of width $2w$, causing **unconditional exponential blowup** $w^{(K)} \ge 2^K w^{(0)}$ even for $d = 1$.
   - **Compiled WSP Circuit-Aware Symbolic IBP**: Exploiting the sparse weight structure ($\operatorname{nnz} = O(d+m)$ under A3) and collapsing verified 2-ReLU idioms executes one $K$-loop sound bound pass in
     $$T_{\text{IBP}} = O\big(K(\operatorname{nnz}(A) + d + m)\big) \;\stackrel{\text{A3}}{=}\; O\big(K(d + m)\big) \text{ FLOPs}.$$
     Moreover, on box-constrained PG with diagonal $Q \succ 0$ and $\eta \le 1/L$ (where $I_d - \eta Q \ge 0$ entrywise), the Symbolic IBP width satisfies the **contractive recursion**:
     $$w_u^{(K)} \;\le\; (1 - \eta \mu)^K w_u^{(0)} + \max\!\left(\frac{\Delta q}{\mu},\; \Delta l,\; \Delta h\right), \tag{9}$$
     (componentwise, hence $\le (1 - \eta \mu)^K w_u^{(0)} + \frac{\Delta q}{\mu} + \Delta l + \Delta h$), remaining **uniformly bounded for all $K \ge 1$** (zero $2^K$ blowup). Similarly, on coupled Dual PG with symbolic substitution $M_{\text{sym}} := |I_m - \alpha A Q^{-1} A^\top|$, whenever $\rho(M_{\text{sym}}) < 1$ (e.g., orthogonal or weakly coupled constraint blocks; **never when $m > d$**, since $I_m - \alpha A Q^{-1} A^\top$ then has eigenvalue 1 and $\rho(M_{\text{sym}}) \ge 1$), the dual interval width remains uniformly bounded for all $K \ge 1$:
     $$\Delta \lambda^{(K)} \;\le\; (I_m - M_{\text{sym}})^{-1} \alpha\big(|A Q^{-1}|\Delta q + \Delta b\big) + M_{\text{sym}}^K \Delta \lambda^{(0)}. \tag{10}$$

3. **(Complexity Reduction from $2^{\Omega(LW)}$ to Polynomial/Linear in Active Constraints $m$):**
   Suppose the compiled safety functional $g_{\text{safe}}$ is provably monotone along $n_{\text{mon}}$ input coordinates (requiring zero branching) and couples $d_{\text{eff}} = n_x - n_{\text{mon}}$ non-monotone coordinates (e.g., $d_{\text{eff}} = 2$ for bilateral pad areas $(A_L, A_R)$ in `CertWSP-Control`, independent of $n_x = 35$ and hidden width $H = 449$), with Symbolic IBP over-approximation gap bounded by $L_{\text{gap}} \operatorname{diam}_\infty(\mathcal{B}_{\text{eff}})$ and strict safety margin $\delta_{\text{safe}} := -\sup_{x \in \mathcal{B}_x} g_{\text{safe}}(x, f_{\Theta_{\text{WSP}}}^{(K)}(x)) > 0$. Then:
   - Sensitivity-driven BaB splitting solely along the $d_{\text{eff}}$ coupled coordinates certifies safety in at most
     $$N_{\text{boxes}} \;\le\; \left\lceil \frac{L_{\text{gap}} \operatorname{diam}_\infty(\mathcal{B}_{\text{eff}})}{\delta_{\text{safe}}} \right\rceil^{d_{\text{eff}}}, \qquad T_{\text{cert}} \;=\; O\!\left(K(d + m) \left(\frac{L_{\text{gap}} \operatorname{diam}_\infty(\mathcal{B}_{\text{eff}})}{\delta_{\text{safe}}}\right)^{d_{\text{eff}}}\right), \tag{11}$$
     independent of ambient hidden width $H$ (avoiding the worst-case $2^{\Omega(LW)}$ ReLU-splitting complexity of dense networks).
   - **Block-Diagonal Additive Scaling**: If the compiled dependency graph decomposes into $B$ decoupled safety blocks of constant coupled dimension $d_{\text{eff}, b} \le c = O(1)$ (e.g., per-pad or per-joint constraints, so $B = \Theta(m)$), total certification time decomposes additively as
     $$T_{\text{cert}}^{\text{block}} \;=\; \sum_{b=1}^B O\!\left(K(d_b + m_b)\left(\frac{L_{\text{gap}, b}\operatorname{diam}(\mathcal{B}_b)}{\delta_{\text{safe}, b}}\right)^{c}\right) \;=\; O\big(K (d + m) \cdot \operatorname{poly}(1/\delta_{\text{safe}})\big),$$
     which is **linear in $m$** (and polynomial in $1/\delta_{\text{safe}}$), versus $2^{\Omega(m)}$ for monolithic coupled verification.

---

### Complete Proof of Theorem 3

**Proof of Part 1 (Soundness & 0% False-Safe Rate).**
We verify inclusion inductively across every primitive of Circuit-Aware Symbolic IBP:
1. *Affine map*: For $W = W_+ + W_-$ ($W_+ = \max(W, 0) \ge 0$, $W_- = \min(W, 0) \le 0$) and any $x \in [x_{\text{lo}}, x_{\text{hi}}]$, $W_+ x \in [W_+ x_{\text{lo}}, W_+ x_{\text{hi}}]$ and $W_- x \in [W_- x_{\text{hi}}, W_- x_{\text{lo}}]$, so $W x + b \in [W_+ x_{\text{lo}} + W_- x_{\text{hi}} + b,\, W_+ x_{\text{hi}} + W_- x_{\text{lo}} + b]$.
2. *Elementwise monotone activations* ($\operatorname{ReLU}, \sigma, \tanh, \operatorname{LeakyReLU}$): Non-decreasing maps preserve intervals identically: $\phi([a, b]) = [\phi(a), \phi(b)]$.
3. *GRU convex blend*: The map $(1-z)n + z h$ over $[z_l, z_u]\times[n_l, n_u]\times[h_l, h_u]$ ($z \in [0, 1]$) is monotone in $(n, h)$ and affine in $z$, attaining exact extrema at $z \in \{z_l, z_u\}$.
4. *Verified 2-ReLU idioms*: Because weights match the template identically (verified by exact parameter check before propagation), $v - \operatorname{ReLU}(v) + \operatorname{ReLU}(-v) \equiv 0 \in [0, 0]$ and $l + \operatorname{ReLU}(\tilde{u} - l) - \operatorname{ReLU}(\tilde{u} - h) \equiv \operatorname{clip}(\tilde{u}, l, h)$. Since $\operatorname{clip}(\tilde{u}, l, h) = \min(\max(\tilde{u}, l), h)$ is non-decreasing in each of $(\tilde{u}, l, h)$ whenever $l \le h$, for every $(\tilde{u}, l, h) \in [\tilde{u}_{\text{lo}}, \tilde{u}_{\text{hi}}] \times [l_{\text{lo}}, l_{\text{hi}}] \times [h_{\text{lo}}, h_{\text{hi}}]$:
   $$\operatorname{clip}(\tilde{u}_{\text{lo}}, l_{\text{lo}}, h_{\text{lo}}) \le \operatorname{clip}(\tilde{u}, l, h) \le \operatorname{clip}(\tilde{u}_{\text{hi}}, l_{\text{hi}}, h_{\text{hi}}).$$
By composition, $\{f_{\Theta_{\text{WSP}}}^{(K)}(x) : x \in \mathcal{B}\} \subseteq [\underline{u}(\mathcal{B}), \overline{u}(\mathcal{B})]$, hence $\sup_{x \in \mathcal{B}} g_{\text{safe}}(x, f_{\Theta_{\text{WSP}}}^{(K)}(x)) \le \overline{g}(\mathcal{B})$. Over any partition $\bigcup_j \mathcal{B}_j = \mathcal{B}_x$, $\max_j \overline{g}(\mathcal{B}_j) \le 0 \implies \sup_{x \in \mathcal{B}_x} g_{\text{safe}}(x, f_{\Theta_{\text{WSP}}}^{(K)}(x)) \le 0$, proving 0% false-safe rate.

**Proof of Part 2 (No $2^K$ Blowup & Linear Per-Pass Cost).**
- *Naive blowup*: Evaluating $v - \operatorname{ReLU}(v) + \operatorname{ReLU}(-v)$ monolithically on $v \in [v_{\text{lo}}, v_{\text{hi}}]$ with $v_{\text{lo}} \ge 0$ gives $[v_{\text{lo}}, v_{\text{hi}}] - [v_{\text{lo}}, v_{\text{hi}}] + [0, 0] = [-(v_{\text{hi}} - v_{\text{lo}}),\, +(v_{\text{hi}} - v_{\text{lo}})]$, whose width is $2(v_{\text{hi}} - v_{\text{lo}}) = 2w$. Iterating $K$ times gives $w^{(K)} \ge 2^K w^{(0)}$.
- *FLOP count*: Each loop executes sparse matrix-vector products on $W_+$ and $W_-$ across $O(\operatorname{nnz}(A) + d + m)$ nonzeros plus $O(d + m)$ coordinatewise operations; over $K$ loops, $T_{\text{IBP}} = O(K(\operatorname{nnz}(A) + d + m)) \stackrel{\text{A3}}{=} O(K(d+m))$.
- *Width contractions (Eqs. (9)–(10))*: On box PG with diagonal $Q = \operatorname{diag}(Q_j)$ and $\eta \le 1/L$, $(I_d - \eta Q)_{jj} = 1 - \eta Q_j \in [0, 1 - \eta\mu]$, so $W_+ = I_d - \eta Q$ and $W_- = 0$, giving $\Delta \tilde{u}^{(k)} = (I_d - \eta Q) \Delta u^{(k)} + \eta \Delta q \le (1 - \eta\mu)\Delta u^{(k)} + \eta\Delta q$ componentwise. By monotonicity and translation equivariance of $\operatorname{clip}$ ($\operatorname{clip}(t + m, l + m, h + m) = \operatorname{clip}(t, l, h) + m$ for any scalar $m \ge 0$), setting $m = \max(\Delta \tilde{u}^{(k)}, \Delta l, \Delta h)$ yields $\operatorname{clip}(\tilde{u}_{\text{hi}}^{(k)}, l_{\text{hi}}, h_{\text{hi}}) \le \operatorname{clip}(\tilde{u}_{\text{lo}}^{(k)} + m, l_{\text{lo}} + m, h_{\text{lo}} + m) = \operatorname{clip}(\tilde{u}_{\text{lo}}^{(k)}, l_{\text{lo}}, h_{\text{lo}}) + m$, hence:
  $$\Delta u^{(k+1)} \le \max\!\Big((1 - \eta\mu)\Delta u^{(k)} + \eta \Delta q,\; \Delta l,\; \Delta h\Big).$$
  Letting $B := \max(\Delta q / \mu,\, \Delta l,\, \Delta h)$, induction on $k$ confirms $\Delta u^{(k)} \le (1 - \eta\mu)^k \Delta u^{(0)} + B$ since $(1-\eta\mu)((1-\eta\mu)^k \Delta u^{(0)} + B) + \eta\Delta q \le (1-\eta\mu)^{k+1}\Delta u^{(0)} + (1 - \eta\mu + \eta\mu)B = (1-\eta\mu)^{k+1}\Delta u^{(0)} + B$ and $\Delta l, \Delta h \le B$, proving Eq. (9).
  Similarly, for Dual PG after symbolic substitution of unconstrained linear coupling $I_m - \alpha A Q^{-1} A^\top$ into one affine step (with box-projection width absorbed into $\Delta b_{\text{eff}}$), split-sign propagation yields $\Delta \lambda^{(k+1)} \le |I_m - \alpha A Q^{-1} A^\top| \Delta \lambda^{(k)} + \alpha(|A Q^{-1}|\Delta q + \Delta b)$. When $\rho(M_{\text{sym}}) < 1$, the Neumann series $\sum_{j=0}^\infty M_{\text{sym}}^j = (I_m - M_{\text{sym}})^{-1} \ge 0$ converges entrywise, yielding Eq. (10).

**Proof of Part 3 (BaB Box & Runtime Complexity).**
Let $s := \lceil L_{\text{gap}} \operatorname{diam}_\infty(\mathcal{B}_{\text{eff}}) / \delta_{\text{safe}} \rceil$. Partitioning each of the $d_{\text{eff}}$ coupled coordinates uniformly into $s$ sub-intervals yields $s^{d_{\text{eff}}}$ sub-boxes $\mathcal{B}_j$, each with $\operatorname{diam}_\infty(\mathcal{B}_{j,\text{eff}}) \le \operatorname{diam}_\infty(\mathcal{B}_{\text{eff}}) / s \le \delta_{\text{safe}} / L_{\text{gap}}$. On every $\mathcal{B}_j$,
$$\overline{g}(\mathcal{B}_j) \le \sup_{x \in \mathcal{B}_j} g_{\text{safe}}(x, f_{\Theta_{\text{WSP}}}^{(K)}(x)) + L_{\text{gap}} \operatorname{diam}_\infty(\mathcal{B}_{j,\text{eff}}) \le -\delta_{\text{safe}} + \delta_{\text{safe}} = 0,$$
so every box certifies immediately (adaptive worst-first BaB visits no more boxes than the uniform refinement at the required resolution, up to a factor of 2 in tree nodes). Multiplying $N_{\text{boxes}} \le s^{d_{\text{eff}}}$ by $T_{\text{IBP}} = O(K(d+m))$ gives Eq. (11). When the dependency graph is block-diagonal across $B$ decoupled blocks, each block's safety specification depends only on its own $d_{\text{eff},b} \le c$ coordinates, so the verifier certifies each block independently and the box counts sum (rather than multiply), yielding $T_{\text{cert}}^{\text{block}} = O(K(d+m)\operatorname{poly}(1/\delta_{\text{safe}}))$. $\square$

---

## 4. Theorem 4 — Zero-Forgetting Composition with Gated Units

### Setting

The hidden state splits into **base units** $h_t \in \mathbb{R}^H$ and **patch units** $p_t \in \mathbb{R}^r$. The patch units are either appended ($H \to H + r$) or already present and unused by the base network. The base policy is $h_t = G(x_t, h_{t-1})$, $a_t = \phi(W_{\text{base}} h_t + \beta)$ with $\phi$ strictly increasing in each coordinate, in closed loop with a plant $x_{t+1} = F_{\text{plant}}(x_t, a_t)$. The composed policy is
$$h_t = G\big(x_t, h_{t-1};\; W_{BS}\, p_{t-1}\big), \qquad p_t = g_t \odot c_t, \qquad a_t = \phi\big((W_{\text{base}} + \Delta W)\, h_t + U p_t + \beta\big), \tag{13}$$
where $W_{BS}$ feeds patch units into the recurrent pre-activations of the base units (all three gates for a GRU), $\Delta W$ changes the readout of base units, $U$ reads out patch units, $g_t$ is the gate and $c_t$ the compiled override code. Both policies start from the same state, with $p_{-1} = \mathbf{0}$.

Let $\mathcal{X}_{\text{base}}$ be the base operating domain and $\mathcal{X}_{\text{haz}}$ a disjoint hazard domain. The conditions below refer to a set $\mathcal{H}$ of observation histories, and the parts of the theorem use two different sets: $\mathcal{H}_{\text{base}}$, the histories that stay in $\mathcal{X}_{\text{base}}$, and $\mathcal{H}_{\text{all}}$, which also contains histories that visit $\mathcal{X}_{\text{haz}}$. Let $\mathcal{U}(\mathcal{H})$ be the span of the base activations that occur on $\mathcal{H}$, and call a patch state $p$ *reachable* if it occurs on $\mathcal{H}$.

**Hypothesis (forward invariance).** Every base closed-loop trajectory that starts in $\mathcal{X}_{\text{base}}$ stays in $\mathcal{X}_{\text{base}}$. Without it, "zero drift for all $t$" is not implied by conditions that only constrain $\mathcal{X}_{\text{base}}$.

**Conditions on $\mathcal{H}$.**
$$\text{(C1)}\;\; \Delta W h = \mathbf{0} \;\; \forall h \in \mathcal{U}(\mathcal{H}), \qquad \text{(C3)}\;\; p_t = \mathbf{0} \;\text{ at every tick of } \mathcal{H} \text{ with } x_t \in \mathcal{X}_{\text{base}},$$
$$\text{(C2a)}\;\; W_{BS}\, p = \mathbf{0} \;\text{ for every reachable } p, \qquad \text{(C2b)}\;\; U \text{ contains only the intended override}.$$
(C2) means (C2a) and (C2b) together. In subspace notation it says that the reachable patch directions $\mathcal{R}$ satisfy $\mathcal{R} \subseteq \ker(W_{hh,\text{base}}) \cap \ker(W_{\text{base}})$. (C2a) is equivalent to $W_{BS} = \mathbf{0}$ exactly when the reachable patch states span $\mathbb{R}^r$.

### Statement

**Theorem 4 (Zero-Forgetting Composition with Gated Units).**

1. **(Sufficiency.)** Under forward invariance, (C1) + (C2) + (C3) on $\mathcal{H}_{\text{base}}$ are sufficient for zero drift: $x_t^{\text{comp}} = x_t^{\text{base}}$ and $a_t^{\text{comp}} = a_t^{\text{base}}$ for all $t \ge 0$ and all $x_0 \in \mathcal{X}_{\text{base}}$. On trajectories that never leave $\mathcal{X}_{\text{base}}$, (C1) + (C3) already suffice.
2. **(Necessity on $\mathcal{X}_{\text{base}}$, with $\mathcal{H} = \mathcal{H}_{\text{base}}$.)** Suppose the drift is zero on every trajectory from $\mathcal{X}_{\text{base}}$ and $U$ is injective.
   - Given (C3), (C1) is necessary. Given (C1), (C3) is necessary.
   - Both are necessary without assuming the other if in addition **(N)** $\;\operatorname{im}(\Delta W|_{\mathcal{U}(\mathcal{H})}) \cap \operatorname{im}(U) = \{\mathbf{0}\}$ holds. Without (N) they can fail together and cancel: $\Delta W = w p^\top$ with one always-open patch unit $-p^\top h_t$ read out through $w$ has zero drift.
   - **(C2) is not necessary on $\mathcal{X}_{\text{base}}$**: with the gate closed, $p_t \equiv \mathbf{0}$ and $W_{BS}$ is never excited.
3. **(Necessity after a hazard, with $\mathcal{H} = \mathcal{H}_{\text{all}}$.)** Call the composition *history-invariant* if, for every observation sequence, including visits to $\mathcal{X}_{\text{haz}}$, the base units follow the same trajectory as in the base policy fed the same sequence. (Observation sequences are compared because an override changes the plant state on purpose.) (C2a) is sufficient. For a $\tanh$ RNN it is also necessary. For a GRU it is necessary up to functionally inert couplings: if $W_{BS}\, p$ changes the update map for some reachable $p$, it changes the next base state for almost every $(x, h)$ at which the system returns. The stronger condition $W_{BS} = \mathbf{0}$ is not necessary: two patch units that always fire together may be coupled with opposite signs. Under (C1), (C2a) and (C3) on $\mathcal{H}_{\text{all}}$, actions agree with the base policy at every tick spent in $\mathcal{X}_{\text{base}}$ again.
4. **(Override on $\mathcal{X}_{\text{haz}}$.)** Under (C1) and (C2) on $\mathcal{H}_{\text{all}}$, the pre-activation is exactly $W_{\text{base}} h_t + \beta + U c_t$ when $g_t = 1$. This is where (C2b) is needed.
5. **(Appended units satisfy the structural conditions by construction.)** Append $r$ units with $\Delta W = \mathbf{0}$ and $W_{BS} = \mathbf{0}$. Then (C1), (C2a) and (N) hold for **any** base activations and on every set of histories, and only the gate condition (C3) and the intended readout (C2b) have to be checked. In float32, (C3) holds bit-exactly for a unit whose reset-gate and update-gate pre-activations are both at most $-104$ and whose candidate has no term outside the reset gate. If the update gate is open, the unit keeps part of its old state after a hazard.
6. **(In-place null-space injection needs two further facts.)** Suppose the patch instead writes along directions $V$ inside the existing width, with $\operatorname{im}(V) \subseteq \ker(W_{\text{base}}) \cap \ker(W_{hh,\text{base}})$ and readout change $\Delta W = U V^\top$.
   - $\Delta W W_{\text{base}}^\top = \mathbf{0}$ guarantees (C1) for every such $\Delta W$ **only if** $\mathcal{U}(\mathcal{H}) \subseteq \operatorname{row}(W_{\text{base}})$. If the activations span $\mathbb{R}^H$, (C1) forces $\Delta W = \mathbf{0}$ and no in-place patch exists, however large the null space is.
   - A GRU carries $z_t \odot h_{t-1}$ elementwise, and this product can leave the null space. It is sufficient that every hidden unit on which $V$ has a nonzero entry is unused by the base network, meaning that its columns in $W_{\text{base}}$ and in all three blocks of $W_{hh,\text{base}}$ are zero. If $V$ mixes in used units, the patch can leak into the base computation after a hazard even though (C2) holds.

   A null-space dimension is therefore not a measure of free capacity.
7. **(Spectral norm and drift under small leaks.)** If $\Delta W W_{\text{base}}^\top = \mathbf{0}$, the composed readout $W_{\text{comp}} = [W_{\text{base}} + \Delta W,\; U]$ satisfies $\sigma_{\max}(W_{\text{comp}})^2 \le \sigma_{\max}(W_{\text{base}})^2 + \sigma_{\max}([\Delta W,\, U])^2$. Let $\|\Delta W h_t\|_2 \le \varepsilon_\perp B_h$, $\|p_t\|_2 \le \varepsilon_g$ and $\|W_{BS}\|_2 \le \varepsilon_{\text{rec}}$ while both trajectories stay in $\mathcal{X}_{\text{base}}$. Let $L_\phi$, $L_{F,a}$, $L_h$ be Lipschitz constants of $\phi$, of the plant in $a$, and of $G$ in its recurrent input, and set
   $$\delta_0 := L_\phi\big(\varepsilon_\perp B_h + \|U\|_2\, \varepsilon_g + \|W_{\text{base}} + \Delta W\|_2\, L_h\, \varepsilon_{\text{rec}}\, \varepsilon_g\big), \qquad \delta_1 := L_{F,a}\, \delta_0 + L_h\, \varepsilon_{\text{rec}}\, \varepsilon_g.$$
   Let $\xi_t = (x_t, h_{t-1})$ and let $L_{\text{cl}}$ be a Lipschitz constant of the base closed-loop map $\xi_t \mapsto \xi_{t+1}$ for the norm $\|x\|_2 + \|h\|_2$. Then
   $$\|x_t^{\text{comp}} - x_t^{\text{base}}\|_2 \;\le\; \|\xi_t^{\text{comp}} - \xi_t^{\text{base}}\| \;\le\; \delta_1 \sum_{k=0}^{t-1} L_{\text{cl}}^k. \tag{12}$$
   For a memoryless base policy ($h_t = G(x_t)$), $\xi_t = x_t$, $\varepsilon_{\text{rec}} = 0$, and $L_{\text{cl}} = L_{F,x} + L_{F,a} L_\pi$. The numerical check covers this case. The bound grows like $L_{\text{cl}}^t$ when $L_{\text{cl}} > 1$, so it is informative only for short horizons or contractive loops.

---

### Complete Proof of Theorem 4

**Parts 1 and 4.** Induct on $t$. If $x_t$, $h_{t-1}$ agree and $p_{t-1} = \mathbf{0}$, then $h_t$ agrees, because $W_{BS}\, p_{t-1} = \mathbf{0}$ whatever $W_{BS}$ is. Forward invariance gives $x_t \in \mathcal{X}_{\text{base}}$, so (C3) gives $p_t = \mathbf{0}$ and (C1) gives $\Delta W h_t = \mathbf{0}$. By (13) the actions agree, hence $x_{t+1}$ agrees. Only (C1) and (C3) were used. On $\mathcal{X}_{\text{haz}}$ with $g_t = 1$, substituting (C1) and (C2) into (13) leaves $W_{\text{base}} h_t + U c_t + \beta$.

**Part 2.** Zero drift and injectivity of $\phi$ give $\Delta W h_t + U p_t = \mathbf{0}$ whenever the base units agree. At $t = 0$ they do. If (C3) holds, $p_t = \mathbf{0}$ for all $t$ (the histories stay in $\mathcal{X}_{\text{base}}$), the base units always agree, and $\Delta W h_t = \mathbf{0}$ on every realized activation, hence on their span: (C1). If (C1) holds, then $U p_0 = \mathbf{0}$, so $p_0 = \mathbf{0}$ by injectivity, so the base units agree at $t = 1$, and so on: (C3). Under (N), $\Delta W h_t = -U p_t$ lies in both images, so both vanish, and the same induction gives (C1) and (C3) together. For the counterexample to unconditional necessity, $w p^\top h_t + w(-p^\top h_t) = \mathbf{0}$.

**Part 3.** If $W_{BS}\, p = \mathbf{0}$ for every reachable $p$, base units never see the patch, so the composition is history-invariant. Conversely, let $p$ be a reachable patch state with $W_{BS}\, p \neq \mathbf{0}$, and consider the tick after it occurs. For $h_t = \tanh(W_x x_t + W h_{t-1} + W_{BS}\, p + \beta_h)$, injectivity of $\tanh$ makes the next base state differ. For a GRU, $D(x, h) := G(x, h; W_{BS}\, p) - G(x, h; \mathbf{0})$ is real-analytic in $(x, h)$, so it either vanishes identically, in which case the coupling is functionally inert, or is nonzero outside a set of Lebesgue measure zero. Once the base units agree, the argument of Part 1 applies at each tick in $\mathcal{X}_{\text{base}}$.

**Parts 5 and 6.** With $\Delta W = \mathbf{0}$, (C1) and (N) are trivial, and $W_{BS} = \mathbf{0}$ is (C2a). For in-place injection, $\Delta W W_{\text{base}}^\top = \mathbf{0}$ says that $\Delta W$ vanishes on $\operatorname{row}(W_{\text{base}})$ and nothing about activations outside it. If $\mathcal{U}(\mathcal{H}) = \mathbb{R}^H$, (C1) reads $\Delta W = \mathbf{0}$. For the skip path, a perturbation $\delta \in \operatorname{im}(V)$ of $h_{t-1}$ contributes $z_t \odot \delta = \operatorname{diag}(z_t)\, \delta$ to $h_t$. Its support lies in the support of $V$, so if those units have zero columns in $W_{\text{base}}$ and $W_{hh,\text{base}}$, the contribution stays in the null space for every $z_t$, and induction applies.

**Part 7.** $\Delta W W_{\text{base}}^\top = \mathbf{0}$ gives $W_{\text{comp}} W_{\text{comp}}^\top = W_{\text{base}} W_{\text{base}}^\top + \Delta W \Delta W^\top + U U^\top$; take spectral norms. For the drift, apply the composed and the base step to the same $\xi$. The recurrent inputs differ by at most $\varepsilon_{\text{rec}} \varepsilon_g$, so $h$ differs by at most $L_h \varepsilon_{\text{rec}} \varepsilon_g$, the action by at most $\delta_0$, and $\xi_{t+1}$ by at most $\delta_1$. Adding the base map's Lipschitz bound gives $e_{t+1} \le L_{\text{cl}}\, e_t + \delta_1$ with $e_0 = 0$, which unrolls to (12). $\square$

**Numerical checks** (`theory/composition_conditions.py`; one condition broken at a time, identical observation sequences):

| Broken condition | Drift on $\mathcal{X}_{\text{base}}$ | Drift after returning from $\mathcal{X}_{\text{haz}}$ | Override error |
|---|---|---|---|
| none | 0 | 0 | < 1e-6 |
| (C1) | 0.0080 | 0.0080 | 0.0031 |
| (C2a) recurrent | **0** | **0.446** | < 1e-6 |
| (C2b) readout | 0 | 0 | 0.45 |
| (C3) | 0.40 | 0.40 | < 1e-6 |

With a rank-5 readout and 64 $\tanh$ units of activation rank 64, an in-place patch that satisfies $\Delta W W_{\text{base}}^\top = \mathbf{0}$ to $2\times10^{-15}$ drifts by 5.4 with its gate closed. The appended version drifts by exactly 0. (That zero holds by construction: the patch columns do not see base activations.) A patch along rotated null-space directions of a GRU leaks 0.96 through the skip path, and one that mixes only unused units leaks 0. Two patch units coupled into the base with opposite signs ($\|W_{BS}\|_2 = 24$) but always firing together cause no drift, which is why (C2a) refers to reachable patch states. The bound (12) held on 200 random recurrent systems with every leak open at once; the drift reached 65% of it.

---

## 5. Proposition 1 — Fixed-Point INT8 (W8-B16) Quantization Stability Bound

### Statement

**Scope.** The proposition needs a contraction factor $\rho < 1$. That holds for the box-constrained PG loop, and for Dual-PG in case (a) of Theorem 1 ($m \le d$, full row rank, no active box). It does **not** cover $m > d$, and therefore does not cover T2; see Remark 5.1.

**Proposition 1 (Fixed-Point INT8 W8-B16 Quantization Stability & KKT Perturbation Bound).**
Let $T : \mathcal{Z} \to \mathcal{Z}$ be a compiled $\rho$-contractive WSP solver loop operator (Theorem 1: either Box-PG with $z = u$, $\rho = \rho_{\text{PG}} < 1$, or full-row-rank Dual-PG with $z = \lambda$, $\rho = \rho_{\text{dual}} < 1$) with unique KKT fixed point $z^\star = T(z^\star)$. Apply **W8-B16 Masked quantization** (8-bit weights, 16-bit biases, mask offsets stored apart from the regular rows):
- Each nonzero weight row $w_r$ (after separating any exact 1-bit binary token-mask entry $M_{\text{mask}}$) is symmetrically quantized to signed 8-bit integer levels $\{-127, \dots, +127\}$ with per-row scale $a_r / 127$ ($a_r := \|w_r\|_\infty$), guaranteeing entrywise weight error $|\hat{w}_{rj} - w_{rj}| \le \delta_W \|w_r\|_\infty$ with $\delta_W := \frac{1}{254} \approx 3.937\times 10^{-3}$;
- Biases and box bounds are stored in IEEE-754 FP16 (`binary16`), guaranteeing $|\hat{b}_r - b_r| \le u_{16} |b_r|$ with $u_{16} := 2^{-11} \approx 4.883\times 10^{-4}$ (for normal biases $|b_r| \ge 2^{-14}$; subnormal floor $2^{-25}$).

Let $\widehat{T}$ denote the resulting quantized loop operator, and suppose on a compact invariant ball $\mathcal{B}_R(z^\star) := \{z : \|z - z^\star\|_2 \le R\} \subseteq \mathcal{Z}$ (with $\|z\|_2 \le B_z$ for all $z \in \mathcal{B}_R(z^\star)$) the per-step quantization perturbation satisfies $\sup_{z \in \mathcal{B}_R(z^\star)} \|\widehat{T}(z) - T(z)\|_2 \le \varepsilon_{\text{quant}}$, where:
- **For Box-PG** ($T(u) = \Pi_{[l,h]}(W_P u + W_q q)$ with $W_P = I_d - \eta Q$, $W_q = -\eta I_d$):
  $$\varepsilon_{\text{quant}}^{\text{PG}} := \|\Delta W_P\|_2 B_u + \|\Delta W_q\|_2 \|q\|_2 + u_{16}(\|l\|_2 + \|h\|_2) \le \frac{1}{254}\!\left(\sqrt{\sum_r s_{P,r} \|W_{P,r}\|_\infty^2}\, B_u + \sqrt{d}\,\eta \|q\|_2\right) + u_{16}(\|l\|_2 + \|h\|_2). \tag{14}$$
- **For Dual-PG** ($T(\lambda) = \operatorname{ReLU}(\lambda + W_{\lambda u} u(\lambda) - W_{\lambda b} b)$ with $u(\lambda) = \Pi_{[l,h]}(W_{u\lambda}\lambda + W_{uq} q)$):
  $$\varepsilon_u := \|\Delta W_{u\lambda}\|_2 B_\lambda + \|\Delta W_{uq}\|_2 \|q\|_2 + u_{16}(\|l\|_2 + \|h\|_2), \qquad \varepsilon_{\text{quant}}^{\text{DPG}} := \|\Delta W_{\lambda\lambda}\|_2 B_\lambda + \|\Delta W_{\lambda u}\|_2 B_u + \|\widehat{W}_{\lambda u}\|_2 \varepsilon_u + \|\Delta W_{\lambda b}\|_2 \|b\|_2 + u_{16} \alpha \|b\|_2, \tag{15}$$
  (where $\Delta W_{\lambda\lambda} = \mathbf{0}$ for exact hardware residual skip and $\|\Delta W\|_2 \le \|\Delta W\|_F \le \frac{1}{254}\sqrt{\sum_r s_r \|W_r\|_\infty^2}$ for every W8 matrix).

Assume $R \ge \max\!\big(\|z^{(0)} - z^\star\|_2,\, \frac{\varepsilon_{\text{quant}}}{1 - \rho}\big)$. Then:
1. **(Uniformly Bounded $K$-Loop Trajectory Error)**: For every loop count $K \ge 1$, $\hat{z}^{(K)} = \widehat{T}^K(z^{(0)}) \in \mathcal{B}_R(z^\star)$ and
   $$\|\hat{z}^{(K)} - z^\star\|_2 \;\le\; \rho^K \|z^{(0)} - z^\star\|_2 + \frac{1 - \rho^K}{1 - \rho}\,\varepsilon_{\text{quant}} \;\le\; \rho^K \|z^{(0)} - z^\star\|_2 + \frac{\varepsilon_{\text{quant}}}{1 - \rho}. \tag{16}$$
2. **(Quantized Fixed-Point & Primal/KKT Residual Bounds)**: Any fixed point $\hat{z}^\star = \widehat{T}(\hat{z}^\star) \in \mathcal{B}_R(z^\star)$ (which exists and is unique whenever $\hat{\rho} := \rho + L_{\Delta T} < 1$) satisfies:
   $$\|\hat{z}^\star - z^\star\|_2 \;\le\; \frac{\varepsilon_{\text{quant}}}{1 - \rho}, \qquad r_{\text{KKT}}(\hat{z}^{(K)}) \;\le\; \frac{1 + \rho}{\alpha}\left(\rho^K \|z^{(0)} - z^\star\|_2 + \frac{1 - \rho^K}{1 - \rho}\,\varepsilon_{\text{quant}}\right), \tag{17}$$
   and in Dual-PG the quantized primal control $\hat{u}^{(K)} = \hat{u}(\hat{\lambda}^{(K)})$ obeys
   $$\|\hat{u}^{(K)} - u^\star\|_2 \;\le\; \varepsilon_u + \frac{\|A Q^{-1/2}\|_2}{\sqrt{\mu}}\left(\rho_{\text{dual}}^K \|\lambda^{(0)} - \lambda^\star\|_2 + \frac{1 - \rho_{\text{dual}}^K}{1 - \rho_{\text{dual}}}\,\varepsilon_{\text{quant}}^{\text{DPG}}\right). \tag{18}$$
3. **(Exact Zero-Violation Conservative Rounding & Why Bounded Dynamic Range + W8-B16 Masked Matter)**:
   Rounding box upper limits **downward** ($\hat{h}_j = \lfloor h_j \rfloor_{\text{fp16}} \le h_j$) and lower limits **upward** ($\hat{l}_j = \lceil l_j \rceil_{\text{fp16}} \ge l_j$) guarantees **exact anytime box feasibility $\hat{u}^{(K)} \in [l, h]$ (0% violation) even in INT8 W8-B16**. Directed rounding can err by up to $2u_{16}$ instead of $u_{16}$, so Eqs. (14)–(18) then hold with $2u_{16}$ in the $l, h$ terms. Conversely, naive W8-B8 (quantizing biases to 8 bits and mixing $M_{\text{mask}}$ into regular rows) amplifies $\varepsilon_{\text{quant}}$ by $O(\frac{M_{\text{mask}}}{254} / u_{16})$ — explaining both why `LoopedWSP` ($\max|w| = 2\times 10^{10}$) overflows fixed-point arithmetic and why naive W8-B8 drops to 10% success while W8-B16 Masked preserves 100% success in 844 B ROM.

---

### Complete Proof of Proposition 1

**Proof.**
*Step 1 (Per-row W8 & FP16 error bounds).*
For any row $w_r$ with $a_r = \|w_r\|_\infty > 0$, symmetric 8-bit quantization maps $w_{rj}$ to $\hat{w}_{rj} = \operatorname{round}(127\, w_{rj}/a_r) \cdot (a_r / 127)$. Since $|\operatorname{round}(t) - t| \le \frac{1}{2}$ for all $|t| \le 127$, we have $|\hat{w}_{rj} - w_{rj}| \le \frac{a_r}{254}$ on every nonzero entry $j \in \operatorname{supp}(w_r)$ (and $0$ on structural zeros, since $\operatorname{round}(0) = 0$). Squaring and summing over all rows with row sparsity $s_r = \|w_r\|_0$ gives:
$$\|\widehat{W} - W\|_2 \le \|\widehat{W} - W\|_F = \sqrt{\sum_r \sum_{j \in \operatorname{supp}(w_r)} |\hat{w}_{rj} - w_{rj}|^2} \le \frac{1}{254}\sqrt{\sum_r s_r \|w_r\|_\infty^2}.$$
For IEEE-754 binary16 (10 explicit + 1 implicit mantissa bits), any normal bias $|b_r| \in [2^{-14}, 65504]$ satisfies $|\hat{b}_r - b_r| \le 2^{-11} |b_r| = u_{16}|b_r|$, hence $\|\hat{b} - b\|_2 \le u_{16}\|b\|_2$.

*Step 2 (Per-step perturbation $\varepsilon_{\text{quant}}$).*
For coordinatewise box projection $\Pi_{[l,h]}(v) = \min(\max(v, l), h)$, the inequality $|\min(a,b) - \min(a',b')| \le \max(|a-a'|, |b-b'|) \le |a-a'| + |b-b'|$ (and identically for $\max$) yields coordinatewise:
$$|\Pi_{[\hat{l},\hat{h}]}(\hat{v}) - \Pi_{[l,h]}(v)| \le |\hat{v} - v| + |\hat{l} - l| + |\hat{h} - h|,$$
hence in $\ell_2$: $\|\Pi_{[\hat{l},\hat{h}]}(\hat{v}) - \Pi_{[l,h]}(v)\|_2 \le \|\hat{v} - v\|_2 + \|\hat{l} - l\|_2 + \|\hat{h} - h\|_2$.
Applying this to Box-PG ($\hat{v} = \widehat{W}_P u + \widehat{W}_q q$, $v = W_P u + W_q q$) immediately yields Eq. (14). Applying it to Dual-PG primal step gives $\|\hat{u}(\lambda) - u(\lambda)\|_2 \le \varepsilon_u$, and then applying 1-Lipschitzness of $\operatorname{ReLU}$ to the dual step yields:
$$\|\widehat{T}(\lambda) - T(\lambda)\|_2 \le \|\Delta W_{\lambda\lambda} \lambda\|_2 + \|\Delta W_{\lambda u} u(\lambda)\|_2 + \|\widehat{W}_{\lambda u}(\hat{u}(\lambda) - u(\lambda))\|_2 + \|\Delta W_{\lambda b} b\|_2 + \|\hat{b}_{\text{dual}} - b_{\text{dual}}\|_2 \le \varepsilon_{\text{quant}}^{\text{DPG}}.$$

*Step 3 (Contraction induction & fixed-point / KKT bounds).*
We prove by induction on $k \ge 0$ that $\hat{z}^{(k)} \in \mathcal{B}_R(z^\star)$ and $\|\hat{z}^{(k)} - z^\star\|_2 \le \rho^k \|z^{(0)} - z^\star\|_2 + \frac{1-\rho^k}{1-\rho}\varepsilon_{\text{quant}}$.
- Base case $k=0$: $\|z^{(0)} - z^\star\|_2 \le R$ by assumption.
- Inductive step $k \to k+1$: Since $\hat{z}^{(k)} \in \mathcal{B}_R(z^\star)$, the triangle inequality and $\rho$-contractivity of $T$ yield:
  $$\|\hat{z}^{(k+1)} - z^\star\|_2 = \|\widehat{T}(\hat{z}^{(k)}) - T(z^\star)\|_2 \le \|\widehat{T}(\hat{z}^{(k)}) - T(\hat{z}^{(k)})\|_2 + \|T(\hat{z}^{(k)}) - T(z^\star)\|_2 \le \varepsilon_{\text{quant}} + \rho \|\hat{z}^{(k)} - z^\star\|_2.$$
  Substituting the inductive bound gives
  $$\|\hat{z}^{(k+1)} - z^\star\|_2 \le \rho^{k+1}\|z^{(0)} - z^\star\|_2 + \varepsilon_{\text{quant}}\!\left(1 + \rho\frac{1 - \rho^k}{1 - \rho}\right) = \rho^{k+1}\|z^{(0)} - z^\star\|_2 + \frac{1 - \rho^{k+1}}{1 - \rho}\varepsilon_{\text{quant}}.$$
  Because the RHS is a convex combination of $\|z^{(0)} - z^\star\|_2 \le R$ and $\frac{\varepsilon_{\text{quant}}}{1-\rho} \le R$ (weights $\rho^{k+1}$ and $1-\rho^{k+1}$), $\|\hat{z}^{(k+1)} - z^\star\|_2 \le R$, completing the induction and proving Eq. (16).
- For any fixed point $\hat{z}^\star = \widehat{T}(\hat{z}^\star) \in \mathcal{B}_R(z^\star)$:
  $$\|\hat{z}^\star - z^\star\|_2 \le \|\widehat{T}(\hat{z}^\star) - T(\hat{z}^\star)\|_2 + \|T(\hat{z}^\star) - T(z^\star)\|_2 \le \varepsilon_{\text{quant}} + \rho \|\hat{z}^\star - z^\star\|_2 \implies \|\hat{z}^\star - z^\star\|_2 \le \frac{\varepsilon_{\text{quant}}}{1 - \rho}.$$
  If $\hat{\rho} = \rho + L_{\Delta T} < 1$, then $\widehat{T}$ is a contraction mapping $\mathcal{B}_R(z^\star)$ into itself (by the same convex-combination argument), so Banach's fixed-point theorem guarantees existence and uniqueness of $\hat{z}^\star$.
- For the KKT residual of $\hat{z}^{(K)}$: using $T(z^\star) = z^\star$,
  $$r_{\text{KKT}}(\hat{z}^{(K)}) = \frac{1}{\alpha}\|T(\hat{z}^{(K)}) - \hat{z}^{(K)}\|_2 = \frac{1}{\alpha}\|(T(\hat{z}^{(K)}) - T(z^\star)) - (\hat{z}^{(K)} - z^\star)\|_2 \le \frac{1 + \rho}{\alpha}\|\hat{z}^{(K)} - z^\star\|_2,$$
  yielding Eq. (17).
- Finally, for Dual-PG primal error, Eq. (3) and triangle inequality give
  $$\|\hat{u}(\hat{\lambda}^{(K)}) - u^\star\|_2 \le \|\hat{u}(\hat{\lambda}^{(K)}) - u(\hat{\lambda}^{(K)})\|_2 + \|u(\hat{\lambda}^{(K)}) - u(\lambda^\star)\|_2 \le \varepsilon_u + \frac{\|A Q^{-1/2}\|_2}{\sqrt{\mu}}\|\hat{\lambda}^{(K)} - \lambda^\star\|_2,$$
  proving Eq. (18). When $\hat{l}_j = \lceil l_j \rceil_{\text{fp16}} \ge l_j$ and $\hat{h}_j = \lfloor h_j \rfloor_{\text{fp16}} \le h_j$ (assuming $\hat{l}_j \le \hat{h}_j$), $[\hat{l}, \hat{h}] \subseteq [l, h]$, so $\hat{u}^{(K)} \in [\hat{l}, \hat{h}] \subseteq [l, h]$ for all $K \ge 1$. $\square$

**Remark 5.1 (INT8 for $m > d$).** The ADMM map $S$ of Theorem 1(c) is nonexpansive but has no known contraction factor. If each quantized step errs by at most $\varepsilon$ along the quantized trajectory, nonexpansiveness gives only
$$\|\hat{v}^{K} - v^{K}\|_2 \le K \varepsilon,$$
which grows with $K$ instead of saturating. The conservative rounding of $l, h$ still protects the box. The rows $Au \le b$ should be checked directly, by evaluating $A u_{\text{out}} - b$ with the FP32 matrix, or by a sampled test of the dequantized network reported as such. **Do not apply (1d) to INT8 iterates**: its derivation needs the exact $E$, and with consecutive INT8 iterates it under-reports the violation on 34% of the instances below. It is valid only if the step $v^{K+1}$ is recomputed in FP32 from the INT8 state. On 400 T2-type instances with row-wise INT8 loop weights, the largest violation at $K = 96$ is 0.0094, against $1.7\times 10^{-6}$ in floating point.

---

## 6. Corollary 1 — Guard Band and State Box for the Compiled Hysteresis Automaton

One hysteresis switch with thresholds $\theta_{\text{off}} < \theta_{\text{on}}$ on a scalar signal $\varphi$ compiles into one GRU unit with update gate 0. Write $\Delta := \theta_{\text{on}} - \theta_{\text{off}}$, gate sharpness $\beta > 0$, candidate bias $c > 0$ and threshold offset $s$:
$$h^+ = \tanh\!\big(c\, \sigma(\beta(\varphi - \theta_{\text{on}} - s + \Delta h))\big), \qquad h \in [0, 1]. \tag{19}$$
The unit is **not** an exact switch near its thresholds: just below $\theta_{\text{on}}$, $c\,\sigma(\cdot)$ is already large enough to latch it.

**Corollary 1.** Let $2e^{-c} \le \eta < \frac12$ be a tolerated mode error and define the guard band
$$\delta_{\text{guard}} := \Delta \eta + \frac{1}{\beta}\ln\frac{c}{\eta}. \tag{20}$$
1. **(Correct mode, for all time.)** From $h \le \eta$: if $\varphi \le \theta_{\text{on}} + s - \delta_{\text{guard}}$ at every tick, $h$ stays in $[0, \eta]$; if $\varphi \ge \theta_{\text{on}} + s$, the unit reaches $h \ge 1 - \eta$ in one tick. From $h \ge 1 - \eta$: if $\varphi \ge \theta_{\text{off}} + s + \Delta\eta$ at every tick, $h$ stays in $[1 - \eta, 1]$; if $\varphi \le \theta_{\text{off}} + s - \delta_{\text{guard}}$, it reaches $h \le \eta$ in one tick.
2. **(No chattering.)** If $\Delta > \delta_{\text{guard}} + \Delta\eta$ and $\varphi$ stays in $[\theta_{\text{off}} + s + \Delta\eta,\; \theta_{\text{on}} + s - \delta_{\text{guard}}]$, the mode never changes. Sensor noise with peak-to-peak amplitude below $\Delta - \delta_{\text{guard}} - \Delta\eta$ can therefore be placed so that it causes no switching.
3. **(No mode leakage inside a declared state box.)** Let mode $m$ add $D_m(x) = (K_m - K_0)x + (b_m - b_0)$ through branches $\operatorname{ReLU}(\pm D_m - B(1 - h_m) - B\sum_{j > m} h_j)$. Declare a state box $\mathcal{X}_{\text{box}}$ and choose
   $$B \ge \frac{1}{1 - \eta}\max_m \max_{x \in \mathcal{X}_{\text{box}}} \|D_m(x)\|_\infty, \tag{21}$$
   which is a finite maximum over box corners. Then every inactive mode contributes exactly 0, and the active mode is reproduced to within $B\eta(1 + n_{\text{higher}})$ per output, where $n_{\text{higher}}$ counts higher-priority switches. Outside the box an inactive mode can leak without bound.

Inside the guard band no claim is made. Choosing $s = \delta_{\text{guard}}/2$ centres the uncertain interval on each threshold, to within $\Delta\eta$; it does not remove it.

**Proof.** Use $\sigma(-a) \le e^{-a}$, $\tanh(a) \le a$ and $1 - \tanh(c/2) \le 2e^{-c} \le \eta$. *Part 1.* If $h \le \eta$ and $\varphi \le \theta_{\text{on}} + s - \delta_{\text{guard}}$, the argument of $\sigma$ is at most $-\beta(\delta_{\text{guard}} - \Delta\eta) = -\ln(c/\eta)$, so $h^+ \le c\, e^{-\ln(c/\eta)} = \eta$. If $\varphi \ge \theta_{\text{on}} + s$, the argument is nonnegative, so $h^+ \ge \tanh(c/2) \ge 1 - \eta$. If $h \ge 1 - \eta$ and $\varphi \ge \theta_{\text{off}} + s + \Delta\eta$, the argument is at least $\beta(-\Delta + \Delta\eta + \Delta(1 - \eta)) = 0$, with the same conclusion. If $h \le 1$ and $\varphi \le \theta_{\text{off}} + s - \delta_{\text{guard}}$, the argument is at most $-\beta\delta_{\text{guard}} \le -\ln(c/\eta)$, so $h^+ \le \eta$. *Part 2* is the first and third cases of Part 1 together. *Part 3.* If mode $m$ is off, $h_m \le \eta$ and both branch arguments are at most $\|D_m\|_\infty - B(1 - \eta) \le 0$. If it is on and all higher switches are off, the branch argument differs from $\pm D_m$ by at most $B\eta(1 + n_{\text{higher}})$ and ReLU is 1-Lipschitz. If a higher switch is on, the argument is at most $\|D_m\|_\infty - B(1 - \eta) \le 0$ as well. $\square$

With $c = 12$, $\Delta = 1$ and $\eta = 10^{-4}$, Eq. (20) gives:
- $\delta_{\text{guard}} = 0.117$ for $\beta = 100$, still the default sharpness of a `HybridGateSpec`. Without an offset ($s = 0$, the first compiler version) that unit latches wrongly at 0.02 and 0.05 below $\theta_{\text{on}}$, so the hypothesis is needed.
- $\delta_{\text{guard}} = 0.0030$ for $\beta = 4096$, $s = 0.00074$, the current T3 preset. The compiler now picks $s$ so that $h^+ = \frac12$ exactly at the threshold. The unit still latches wrongly 0.0005 below $\theta_{\text{on}}$.

The numerical check holds the signal at the guard distance for 2,000 ticks in both cases and finds mode errors below $\eta$ and no chattering.
