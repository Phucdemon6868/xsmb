"""All probability models. Each returns an array (T+1, 100): P(n appears at least once in draw t)."""
import numpy as np, warnings
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier
import statsmodels.api as sm
from baseline import P0
warnings.filterwarnings("ignore")
STRENGTHS = [10, 30, 100, 300, 1000, 3000, 10000, 30000]


def clip(p):
    return np.clip(p, 1e-4, 1 - 1e-4)


def ll(p, y):
    p = clip(p)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def cum(a):
    return np.vstack([np.zeros(a.shape[1]), np.cumsum(a, 0)])


def pick(cands, y, va):
    """Choose the candidate with the lowest validation log loss."""
    best = min(cands, key=lambda k: ll(cands[k][va], y[va]))
    return cands[best], best


def statistical(counts, occ, weekdays, X, names, y, tr, va):
    T = len(occ); o = occ.astype(float); x = counts.astype(float)
    oc, xc = cum(o), cum(x); n = np.arange(T + 1)[:, None]
    out, par = {}, {}
    out["baseline_theoretical"] = np.full((T + 1, 100), P0)
    g = (oc.sum(1) + 100 * P0) / (100 * n[:, 0] + 100)
    out["empirical_global"] = np.repeat(g[:, None], 100, 1)
    out["laplace_per_number"] = (oc + 1) / (n + 2)
    out["beta_binomial"], par["beta_binomial"] = pick({s: (oc + s * P0) / (n + s) for s in STRENGTHS}, y, va)
    cands = {}
    for s in STRENGTHS:
        theta = (xc + s / 100) / (27 * n + s)
        cands[s] = 1 - (1 - theta) ** 27
    out["dirichlet_multinomial"], par["dirichlet_multinomial"] = pick(cands, y, va)

    def window(w, s):
        lo = np.maximum(np.arange(T + 1) - w, 0)
        return (oc - oc[lo] + s * P0) / (np.arange(T + 1) - lo + s)[:, None]

    W = {}
    for w in (7, 14, 30):
        out[f"window_{w}"], s = pick({s: window(w, s) for s in [1] + STRENGTHS}, y, va)
        par[f"window_{w}"] = s
        W[w] = out[f"window_{w}"]
    # 7/14/30 weighted, overlapping vs non-overlapping segments (7, previous 7, 16 before)
    def seg(a, b, s):
        i = np.arange(T + 1); hi = np.maximum(i - a, 0); lo = np.maximum(i - b, 0)
        return (oc[hi] - oc[lo] + s * P0) / ((hi - lo) + s)[:, None]
    grid = [(a / 10, b / 10, (10 - a - b) / 10) for a in range(11) for b in range(11 - a)]
    for tag, parts in (("overlap", [W[7], W[14], W[30]]),
                       ("disjoint", [seg(0, 7, 100), seg(7, 14, 100), seg(14, 30, 100)])):
        c = {w: sum(wi * q for wi, q in zip(w, parts)) for w in grid}
        out[f"w7_14_30_{tag}"], par[f"w7_14_30_{tag}"] = pick(c, y, va)
    cands = {}
    for hl in (5, 10, 20, 40, 80, 160, 320):
        a = 0.5 ** (1 / hl); e = np.full((T + 1, 100), P0)
        for t in range(T):
            e[t + 1] = a * e[t] + (1 - a) * o[t]
        for lam in (0.02, 0.05, 0.1, 0.25, 0.5, 1.0):
            cands[(hl, lam)] = P0 + lam * (e - P0)
    out["ewma"], par["ewma"] = pick(cands, y, va)

    # first-order Markov chain per number (present / absent)
    cands = {}
    trans = np.zeros((T + 1, 2, 100)); seen = np.zeros_like(trans)
    a1 = np.zeros((2, 100)); a0 = np.zeros((2, 100))
    for t in range(1, T + 1):
        prev = occ[t - 1].astype(int)
        trans[t] = a1; seen[t] = a0
        if t < T:
            a0[prev, np.arange(100)] += 1; a1[prev, np.arange(100)] += o[t]
    for s in STRENGTHS:
        p = np.full((T + 1, 100), P0)
        for t in range(1, T + 1):
            st = occ[t - 1].astype(int); c = np.arange(100)
            p[t] = (trans[t, st, c] + s * P0) / (seen[t, st, c] + s)
        cands[s] = p
    out["markov_chain"], par["markov_chain"] = pick(cands, y, va)

    # discrete-time survival: pooled hazard by current gap
    gap = X[:, :, names.index("days_since_last_appearance")].astype(int)
    G = np.minimum(gap, 40)
    hit, risk = np.zeros(41), np.zeros(41); p = np.full((T + 1, 100), P0)
    for t in range(T + 1):
        h = (hit + 200 * P0) / (risk + 200); p[t] = h[G[t]]
        if t < T:
            np.add.at(risk, G[t], 1); np.add.at(hit, G[t], o[t])
    out["survival_gap"] = p
    for lag in (1, 2, 3, 7):
        out[f"transition_lag{lag}"] = X[:, :, names.index(f"transition_score_lag_{lag}")].astype(float)
    out["weekday"] = X[:, :, names.index("weekday_score")].astype(float)
    out["hmm_2state"], par["hmm_2state"] = hmm(o, tr)
    return out, par


def hmm(o, tr, iters=60):
    """Pooled 2-state HMM (Baum-Welch on training draws), then causal filtering."""
    T = len(o); obs = o[tr]
    A = np.array([[0.9, 0.1], [0.1, 0.9]]); B = np.array([0.2, 0.28]); pi = np.array([.5, .5])
    for _ in range(iters):
        n = len(obs)
        E = np.where(obs[:, :, None] > 0, B, 1 - B)
        al = np.zeros((n, 100, 2)); be = np.ones_like(al); c = np.zeros((n, 100))
        for t in range(n):
            a = (pi if t == 0 else al[t - 1] @ A) * E[t]
            c[t] = a.sum(1); al[t] = a / c[t][:, None]
        for t in range(n - 2, -1, -1):
            be[t] = (E[t + 1] * be[t + 1]) @ A.T / c[t + 1][:, None]
        gam = al * be; gam /= gam.sum(2, keepdims=True)
        xi = np.zeros((2, 2))
        for i in range(2):
            for j in range(2):
                xi[i, j] = (al[:-1, :, i] * A[i, j] * E[1:, :, j] * be[1:, :, j] / c[1:]).sum()
        A = xi / xi.sum(1, keepdims=True)
        pi = gam[0].mean(0)
        B = (gam * obs[:, :, None]).sum((0, 1)) / gam.sum((0, 1))
    p = np.zeros((T + 1, 100)); state = np.tile(pi, (100, 1))
    for t in range(T + 1):
        p[t] = state @ B
        if t < T:
            post = state * np.where(o[t][:, None] > 0, B, 1 - B)
            state = post / post.sum(1, keepdims=True) @ A
    return p, {"A": A.round(4).tolist(), "B": B.round(4).tolist()}


def walk_forward(fit, X, y, start, warm, every):
    """Refit every `every` draws on draws strictly before the block."""
    T = len(y)
    p = np.full((T + 1, 100), P0)
    for a in range(start, T + 1, every):
        b = min(a + every, T + 1)
        pred = fit(X[warm:a].reshape(-1, X.shape[2]), y[warm:a].ravel())
        p[a:b] = pred(X[a:b].reshape(-1, X.shape[2])).reshape(-1, 100)
    return p


def logistic(C=0.001, penalty="l2"):
    def fit(A, b):
        sc = StandardScaler().fit(A)
        solver = "liblinear" if penalty == "l1" else "lbfgs"
        # scikit-learn 1.8 replaced `penalty` with `l1_ratio`; 1.10 removed `penalty`
        params = LogisticRegression().get_params()
        if params.get("penalty", None) == "l2":          # older releases
            kw = dict(penalty=penalty)
        else:
            kw = dict(l1_ratio=1.0 if penalty == "l1" else 0.0)
        m = LogisticRegression(C=C, solver=solver, max_iter=300, **kw)
        if penalty == "l1":                      # liblinear is slow: thin the rows
            m.fit(sc.transform(A[::4]), b[::4])
        else:
            m.fit(sc.transform(A), b)
        return lambda Z: m.predict_proba(sc.transform(Z))[:, 1]
    return fit


def poisson_reg(A, c):
    sc = StandardScaler().fit(A)
    m = PoissonRegressor(alpha=1.0, max_iter=300).fit(sc.transform(A), c)
    return lambda Z: 1 - np.exp(-m.predict(sc.transform(Z)))


def negbin_reg(cols):
    def fit(A, c):
        sc = StandardScaler().fit(A[:, cols])
        M = sm.add_constant(sc.transform(A[:, cols]))
        aux = sm.GLM(c, M, family=sm.families.Poisson()).fit()
        mu = aux.fittedvalues
        alpha = max(float((((c - mu) ** 2 - c) / mu ** 2).mean()), 1e-4)   # moment estimate
        m = sm.GLM(c, M, family=sm.families.NegativeBinomial(alpha=alpha)).fit()
        def pred(Z):
            mu = m.predict(sm.add_constant(sc.transform(Z[:, cols]), has_constant="add"))
            return 1 - (1 + alpha * mu) ** (-1 / alpha)
        return pred
    return fit


def forest(cls, seed):
    def fit(A, b):
        m = cls(n_estimators=100, max_depth=6, min_samples_leaf=500, max_features="sqrt",
                bootstrap=True, max_samples=min(100000, len(b)), n_jobs=2, random_state=seed).fit(A, b)
        return lambda Z: m.predict_proba(Z)[:, 1]
    return fit


def lgbm(params, seed):
    def fit(A, b):
        m = lgb.train(dict(objective="binary", verbosity=-1, seed=seed, num_threads=2, deterministic=True,
                           force_row_wise=True, **params["p"]), lgb.Dataset(A, b), params["rounds"])
        return lambda Z: m.predict(Z)
    return fit


def xgboost_(seed):
    def fit(A, b):
        m = xgb.XGBClassifier(n_estimators=80, max_depth=3, learning_rate=0.02, min_child_weight=200,
                              subsample=0.8, colsample_bytree=0.8, reg_lambda=10, n_jobs=2,
                              random_state=seed, tree_method="hist").fit(A, b)
        return lambda Z: m.predict_proba(Z)[:, 1]
    return fit


def catboost_(seed):
    def fit(A, b):
        m = CatBoostClassifier(iterations=100, depth=4, learning_rate=0.02, l2_leaf_reg=20,
                               random_seed=seed, verbose=False, thread_count=2,
                               allow_writing_files=False).fit(A, b)
        return lambda Z: m.predict_proba(Z)[:, 1]
    return fit


def platt(p, y, va):
    """Calibrate on validation. A negative slope means the score ranks backwards: flatten it."""
    z = logit(clip(p))
    zv = z[va].ravel()
    if zv.std() < 1e-8:
        return np.full_like(p, y[va].mean()), (0.0, float(logit(y[va].mean())))
    m = LogisticRegression(C=1e6, max_iter=1000).fit(((zv - zv.mean()) / zv.std())[:, None], y[va].ravel())
    a = max(float(m.coef_[0, 0]), 0.0) / zv.std()
    b = float(m.intercept_[0]) - a * zv.mean() if a > 0 else float(logit(y[va].mean()))
    return expit(a * z + b), (a, b)
