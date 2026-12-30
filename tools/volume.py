"""A prototype of the volume model for polyhedra (the 3D shapes demo): two
bodies of Lennard-Jones material, density rho, interact by

    U = rho^2 int_Vi int_Vj phi_c(|x - y|) dV dV

with phi_c = -Laplacian psi_c, where

    psi_c(r) = 4 (-r^-10 / 90 + r^-4 / 12) + a + b r^2 + c r^4   (r < rc), 0 beyond

and a, b, c are chosen so psi_c, psi_c' and psi_c'' vanish at rc:
phi_c = 4 (r^-12 - r^-6) - 6 b - 20 c r^2 is LJ less a constant and an r^2
term, ending smoothly at rc. Twice the divergence theorem (with
grad_x . grad_y psi(x - y) = -Laplacian psi) gives

    U = rho^2 sum over faces F of i, G of j of (n_F . n_G) int_F int_G psi_c(|x - y|) dA dA

and, psi_c being 0 beyond rc, a pair of faces farther than rc apart adds
exactly nothing: only faces near each other need computing.

The inner integral, Phi_G(x) = int_G psi_c(|x - y|) dA_y, is done in polar
coordinates about x's foot on G's plane: a sum over G's edges of an
integral over the angle (Gauss, split where the circle r = rc crosses the
edge) of the radial integral, exact (F, below). Its gradient likewise:
along G's normal, h times a sum of the same kind with psi_c for F; in G's
plane, -the integral of psi_c around G's edges times their outward normals
(the divergence theorem in the plane). The outer integral, over F, is a
Gauss rule on F's triangles (from its centroid).

Force and torque on i, from U's derivatives (x on F moving with i; F's
normal turning with it):

    F_i = -rho^2 sum (n_F . n_G) int_F grad Phi_G dA
    T_i = -rho^2 sum [ (n_F x n_G) int_F Phi_G dA + (n_F . n_G) int_F (x - c_i) x grad Phi_G dA ]

Checked here against the volume integral done directly (composite Gauss
on tetrahedra) and against finite differences.

    python tools/volume.py
"""
import sys, os, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import polyhedra as ph

RHO2 = 4.0
RC = 2.5

# ── psi_c and phi_c ──────────────────────────────────────────────

def coefficients(rc):
    """a, b, c: psi_c, psi_c', psi_c'' all 0 at rc"""
    # psi_LJ = 4 (-r^-10/90 + r^-4/12); its derivatives
    p0 = 4 * (-rc ** -10 / 90 + rc ** -4 / 12)
    p1 = 4 * (10 * rc ** -11 / 90 - 4 * rc ** -5 / 12)
    p2 = 4 * (-110 * rc ** -12 / 90 + 20 * rc ** -6 / 12)
    # 2 b rc + 4 c rc^3 = -p1 ; 2 b + 12 c rc^2 = -p2
    A = np.array([[2 * rc, 4 * rc ** 3], [2, 12 * rc ** 2]])
    b, c = np.linalg.solve(A, [-p1, -p2])
    a = -p0 - b * rc ** 2 - c * rc ** 4
    return a, b, c

CA, CB, CC = coefficients(RC)

def set_rc(rc, rho2=None):
    """the cut (and the density squared): psi_c's coefficients anew"""
    global RC, CA, CB, CC, RHO2
    RC = rc; CA, CB, CC = coefficients(rc)
    if rho2 is not None: RHO2 = rho2

def psi(r):
    r = np.asarray(r, float)
    v = 4 * (-r ** -10 / 90 + r ** -4 / 12) + CA + CB * r ** 2 + CC * r ** 4
    return np.where(r < RC, v, 0.0)

def Fr(r):
    """an antiderivative of r psi_c(r) (r < rc)"""
    return 4 * (r ** -8 / 720 - r ** -2 / 24) + CA * r ** 2 / 2 + CB * r ** 4 / 4 + CC * r ** 6 / 6

def phi(r):
    r = np.asarray(r, float)
    v = 4 * (r ** -12 - r ** -6) - 6 * CB - 20 * CC * r ** 2
    return np.where(r < RC, v, 0.0)

# ── bodies ───────────────────────────────────────────────────────

class Body:
    def __init__(self, name, centre=(0, 0, 0), R=np.eye(3), scale=1.0):
        d = next(ph.solid(n, f(), e) for n, f, e in ph.SOLIDS if n == name)
        self.name = name
        self.local = d['verts'] * scale
        self.faces = d['faces']
        self.edges = d['edges']
        self.place(np.array(centre, float), R)

    def place(self, centre, R):
        self.c = np.asarray(centre, float)
        self.R = R
        self.V = self.local @ R.T + self.c
        self.N = []
        for f in self.faces:
            n = np.cross(self.V[f[1]] - self.V[f[0]], self.V[f[2]] - self.V[f[0]])
            self.N.append(n / np.linalg.norm(n))
        self.fc = [self.V[f].mean(0) for f in self.faces]
        self.fr = [np.linalg.norm(self.V[f] - self.V[f].mean(0), axis=1).max() for f in self.faces]
        return self

    def moved(self, dc=(0, 0, 0), dR=np.eye(3)):
        b = Body.__new__(Body)
        b.__dict__.update(self.__dict__)
        return b.place(self.c + np.asarray(dc, float), dR @ self.R)

def rot(axis, t):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K

def random_rot(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def min_dist(bi, bj):
    """the least distance between the two (convex, apart) bodies: of each's
    vertices to the other's faces, and of their edges"""
    best = np.inf
    for A, B in ((bi, bj), (bj, bi)):
        for p in A.V:
            for f, n in zip(B.faces, B.N):
                best = min(best, np.linalg.norm(p - ph.nearest_on_face(p, B.V, f, n)))
    for a, b, _, _ in bi.edges:
        for c, d, _, _ in bj.edges:
            best = min(best, ph.seg_dist(bi.V[a], bi.V[b], bj.V[c], bj.V[d]))
    return best

def placed_at(bi, bj_name, Rj, direction, gap, scale=1.0):
    """body bj_name turned Rj, along direction from bi, as far as puts their
    nearest points gap apart"""
    u = np.asarray(direction, float); u /= np.linalg.norm(u)
    lo, hi = 0.0, 20.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        bj = Body(bj_name, bi.c + u * mid, Rj, scale)
        ok = min_dist(bi, bj) if _convex_apart(bi, bj) else -1
        if ok < gap: lo = mid
        else: hi = mid
    return Body(bj_name, bi.c + u * hi, Rj, scale)

def _convex_apart(bi, bj):
    """whether some face of either separates them (enough for these tests:
    edge-edge separating axes left out, so an overlap may be missed)"""
    for A, B in ((bi, bj), (bj, bi)):
        for f, n in zip(A.faces, A.N):
            if np.all((B.V - A.V[f[0]]) @ n > 0): return True
    for a, b, _, _ in bi.edges:
        for c, d, _, _ in bj.edges:
            n = np.cross(bi.V[b] - bi.V[a], bj.V[d] - bj.V[c])
            if np.linalg.norm(n) < 1e-9: continue
            pi, pj = bi.V @ n, bj.V @ n
            if pi.max() < pj.min() or pj.max() < pi.min(): return True
    return False

# ── quadrature rules ─────────────────────────────────────────────

def gauss01(n, m=1):
    """composite Gauss-Legendre on [0, 1]: m pieces of n points"""
    x, w = np.polynomial.legendre.leggauss(n)
    xs = np.concatenate([(k + (x + 1) / 2) / m for k in range(m)])
    ws = np.concatenate([w / 2 / m for _ in range(m)])
    return xs, ws

def tri_rule(A, B, C, n, m=1):
    """points and weights on triangle ABC (collapsed: x = A + u (B - A) + v (1 - u) (C - A))"""
    x, w = gauss01(n, m)
    U, Vv = np.meshgrid(x, x, indexing='ij'); W = np.outer(w, w)
    U, Vv, W = U.ravel(), Vv.ravel(), W.ravel()
    area2 = np.linalg.norm(np.cross(B - A, C - A))
    P = A + np.outer(U, B - A) + np.outer(Vv * (1 - U), C - A)
    return P, W * area2 * (1 - U)

# (symmetric rules on a triangle, Dunavant's: barycentric orbits and
# weights summing to 1; degree 2, 4 and 5)
DUNAVANT = {
    1: [((1 / 3, 1 / 3, 1 / 3), 1.0)],
    3: [((2 / 3, 1 / 6, 1 / 6), 1 / 3)],
    6: [((0.108103018168070, 0.445948490915965, 0.445948490915965), 0.223381589678011),
        ((0.816847572980459, 0.091576213509771, 0.091576213509771), 0.109951743655322)],
    7: [((1 / 3, 1 / 3, 1 / 3), 0.225),
        ((0.059715871789770, 0.470142064105115, 0.470142064105115), 0.132394152788506),
        ((0.797426985353087, 0.101286507323456, 0.101286507323456), 0.125939180544827)],
}

def _orbit(b):
    a, c, d = b
    if a == c == d: return [b]
    return [(a, c, d), (c, a, d), (c, d, a)]

def dunavant(A, B, C, npts, k=1):
    """triangle ABC cut into k^2 alike, each by Dunavant's npts-point rule"""
    pts, wts = [], []
    area = 0.5 * np.linalg.norm(np.cross(B - A, C - A)) / k ** 2
    E1, E2 = (B - A) / k, (C - A) / k
    subs = [(A + i * E1 + j * E2, E1, E2) for i in range(k) for j in range(k - i)] + \
           [(A + (i + 1) * E1 + (j + 1) * E2, -E1, -E2) for i in range(k) for j in range(k - i - 1)]
    for o, e1, e2 in subs:
        for b, w in DUNAVANT[npts]:
            for l0, l1, l2 in _orbit(b):
                pts.append(o + l1 * e1 + l2 * e2); wts.append(w * area)
    return np.array(pts), np.array(wts)

def face_rule2(V, f, npts, h0):
    """face f: a quadrilateral by an n x n Gauss tensor on it (n from npts:
    6 -> 3, 7 -> 3, 3 -> 2), cut into k x k with k = ceil(longest edge / h0);
    else its centroid's fan of triangles, each cut into k^2 alike, k = ceil(its
    longest side / h0), by Dunavant's npts rule"""
    P = V[f]
    if len(f) == 4:
        n = 2 if npts == 3 else 3
        k = max(1, int(np.ceil(max(np.linalg.norm(P[(i + 1) % 4] - P[i]) for i in range(4)) / h0 - 1e-6)))
        x, w = gauss01(n, k)
        U, Vv = [a.ravel() for a in np.meshgrid(x, x, indexing='ij')]
        W = np.outer(w, w).ravel()
        X = (np.outer((1 - U) * (1 - Vv), P[0]) + np.outer(U * (1 - Vv), P[1]) + np.outer(U * Vv, P[2]) + np.outer((1 - U) * Vv, P[3]))
        # (the bilinear map's Jacobian; a parallelogram's is constant)
        dU = np.outer(1 - Vv, P[1] - P[0]) + np.outer(Vv, P[2] - P[3])
        dV = np.outer(1 - U, P[3] - P[0]) + np.outer(U, P[2] - P[1])
        return X, W * np.linalg.norm(np.cross(dU, dV), axis=1)
    c = P.mean(0)
    pts, wts = [], []
    for i in range(len(f)):
        A, B = P[i], P[(i + 1) % len(f)]
        k = max(1, int(np.ceil(max(np.linalg.norm(B - A), np.linalg.norm(A - c), np.linalg.norm(B - c)) / h0 - 1e-6)))
        X, W = dunavant(c, A, B, npts, k)
        pts.append(X); wts.append(W)
    return np.concatenate(pts), np.concatenate(wts)

def face_rule(V, f, n, m=1):
    """face f: its centroid's fan of triangles, n x n points each (m x m pieces)"""
    c = V[f].mean(0)
    pts, wts = [], []
    for k in range(len(f)):
        P, W = tri_rule(c, V[f[k]], V[f[(k + 1) % len(f)]], n, m)
        pts.append(P); wts.append(W)
    return np.concatenate(pts), np.concatenate(wts)

def tet_rule(P0, P1, P2, P3, n, m=1):
    x, w = gauss01(n, m)
    U, Vv, Wc = [a.ravel() for a in np.meshgrid(x, x, x, indexing='ij')]
    W = (w[:, None, None] * w[None, :, None] * w[None, None, :]).ravel()
    det = abs(np.linalg.det(np.array([P1 - P0, P2 - P0, P3 - P0])))
    P = P0 + np.outer(U, P1 - P0) + np.outer(Vv * (1 - U), P2 - P0) + np.outer(Wc * (1 - U) * (1 - Vv), P3 - P0)
    return P, W * det * (1 - U) ** 2 * (1 - Vv)

def body_rule(b, n, m=1):
    """the body's volume: tetrahedra from its centre to its faces' fans
    (the centre at P0, where the collapsed rule bunches its points; the
    faces, where the material meets the other body's, get the finer side)"""
    pts, wts = [], []
    for f in b.faces:
        for k in range(1, len(f) - 1):
            P, W = tet_rule(b.c, b.V[f[0]], b.V[f[k]], b.V[f[k + 1]], n, m)
            pts.append(P); wts.append(W)
    return np.concatenate(pts), np.concatenate(wts)

# ── the reference: the volume integral done directly ─────────────

def _plane_dist(P, b):
    return np.max(np.stack([(P - b.V[f[0]]) @ n for f, n in zip(b.faces, b.N)]), axis=0)

def volume_energy(bi, bj, n=4, m=2):
    Pi, Wi = body_rule(bi, n, m)
    Pj, Wj = body_rule(bj, n, m)
    # (only points of i within rc of j, and back: a point's distance from a
    # convex body is at least its height over the body's farthest face plane)
    ki = _plane_dist(Pi, bj) < RC
    kj = _plane_dist(Pj, bi) < RC
    Pi, Wi, Pj, Wj = Pi[ki], Wi[ki], Pj[kj], Wj[kj]
    u = 0.0
    for s in range(0, len(Pi), 2000):
        d = np.linalg.norm(Pi[s:s + 2000, None, :] - Pj[None, :, :], axis=2)
        u += Wi[s:s + 2000] @ phi(d) @ Wj
    return RHO2 * u

# ── the inner integral over a face, and its gradient ─────────────

def _angle_rule(lo, hi, ng):
    """Gauss on [lo, hi] (each row its own interval)"""
    x, w = np.polynomial.legendre.leggauss(ng)
    mid, half = (hi + lo) / 2, (hi - lo) / 2
    return mid[:, None] + half[:, None] * x[None, :], half[:, None] * w[None, :]

# how face_phi2 places an edge piece's points: 'gauss' (in t), 'sinh' (u =
# t - s = d sinh xi, d = |sd|: graded toward the foot, for the 1/rho^2
# there), 'sinh2' (d = sqrt(h^2 + sd^2))
EDGE = {'rule': 'gauss', 'floor': 1e-3}

def _edge_rule(ulo, uhi, sd, h, ng):
    """points u (from the foot along the edge) on [ulo, uhi], and weights"""
    if EDGE['rule'] == 'gauss':
        return _angle_rule(ulo, uhi, ng)
    d = np.abs(sd) if EDGE['rule'] == 'sinh' else np.sqrt(sd ** 2 + h ** 2)
    d = np.maximum(d, EDGE['floor'])
    X, W = _angle_rule(np.arcsinh(ulo / d), np.arcsinh(uhi / d), ng)
    return d[:, None] * np.sinh(X), W * d[:, None] * np.cosh(X)

def face_phi(X, V, f, n, ng=6, grad=True):
    """Phi_G(X) = int_G psi_c(|X - y|) dA_y for G = face f (vertices V,
    counterclockwise about its normal n), at points X (N x 3); and its
    gradient (N x 3). Evaluations: (edges x 3 x ng) for Phi, as many again,
    and (edges x 4 x ng) for the gradient."""
    X = np.atleast_2d(X)
    h = (X - V[f[0]]) @ n                       # signed height over G's plane
    ah = np.abs(h)
    P = X - np.outer(h, n)                      # feet
    rk2 = RC ** 2 - h ** 2                      # where r = rc in the plane (squared)
    val = np.zeros(len(X)); gn = np.zeros(len(X)); gp = np.zeros((len(X), 3))
    # (the radial integrals' lower ends, at r = |h|, times the angle the
    # face subtends at the foot (2 pi inside it, 0 outside): applied at
    # the end, so a foot outside the face on its plane (h = 0) adds 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        F0 = np.where(ah < RC, Fr(np.minimum(ah, RC)), Fr(RC))
        p0 = psi(np.minimum(ah, RC))
    ang = np.zeros(len(X))
    for k in range(len(f)):
        a, b = V[f[k]], V[f[(k + 1) % len(f)]]
        L = np.linalg.norm(b - a); u = (b - a) / L
        mo = np.cross(u, n)                     # outward, in the plane
        s = (P - a) @ u                         # foot's place along the edge's line
        q = a + np.outer(s, u)
        dv = q - P
        d = np.linalg.norm(dv, axis=1)
        sg = np.sign(dv @ mo)                   # + where the foot is inside this edge
        # (the angle at the foot from the perpendicular to the edge's line)
        aa, ab = np.arctan2(-s, d), np.arctan2(L - s, d)
        rk = np.sqrt(np.maximum(rk2, 0.0))
        ak = np.where(rk > d, np.arccos(np.clip(d / np.maximum(rk, 1e-300), -1, 1)), 0.0)
        cuts = [aa, np.clip(-ak, aa, ab), np.clip(ak, aa, ab), ab]
        live = (d > 1e-12) & (ah < RC)
        for j in range(3):
            A, W = _angle_rule(cuts[j], cuts[j + 1], ng)
            rho = d[:, None] / np.cos(A)
            R = np.minimum(np.sqrt(h[:, None] ** 2 + rho ** 2), RC)
            val += np.where(live, sg * np.sum(W * Fr(R), axis=1), 0.0)
            if grad:
                gn += np.where(live, sg * np.sum(W * psi(R), axis=1), 0.0)
        ang += np.where(live, sg * (ab - aa), 0.0)
        if grad:
            # (in the plane: -int over the edge of psi_c, outward; the
            # integrand peaks at the foot's place s and ends at r = rc)
            e2 = h ** 2 + d ** 2
            te = np.sqrt(np.maximum(RC ** 2 - e2, 0.0))
            ts = [np.zeros_like(s), np.clip(s - te, 0, L), np.clip(s, 0, L), np.clip(s + te, 0, L), np.full_like(s, L)]
            tot = np.zeros(len(X))
            for j in range(4):
                T, W = _angle_rule(ts[j], ts[j + 1], ng)
                r = np.sqrt(e2[:, None] + (T - s[:, None]) ** 2)
                tot += np.sum(W * psi(r), axis=1)
            gp -= np.outer(tot, mo)
    inside = np.abs(ang) > 1e-6
    val -= np.where(inside, np.where(inside, F0, 0.0) * ang, 0.0)
    gn -= np.where(inside, np.where(inside, p0, 0.0) * ang, 0.0)
    g = gp + np.outer(h * gn, n)
    return val, g

def face_phi2(X, V, f, n, ng=6, grad=True):
    """Phi_G and its gradient as face_phi, but by edges: in G's plane, with
    K(rho) rho-hat whose divergence is psi_c(sqrt(h^2 + rho^2)) (rho K = the
    radial integral, F(R) - F(h)), the divergence theorem makes Phi_G a sum
    over G's edges of int_0^L (F(R(t)) - c) sd / rho(t)^2 dt: sd the foot's
    signed distance from the edge's line (+ inside), rho(t) from the foot to
    the edge's point t. c is F at the face's nearest point to X (exactly
    F(|h|) with the foot inside, as K must be regular there; any c with it
    outside, as then the edges' angles sum to 0): continuous, and keeping
    the integrand smooth where the foot is near an edge. F(min(R, rc)) is
    C^3, so no splitting at rc. The normal derivative: the same with psi_c
    and h times it; the in-plane, -psi_c around the edges (outward)."""
    X = np.atleast_2d(X)
    h = (X - V[f[0]]) @ n
    P = X - np.outer(h, n)
    # (the foot's distance from the face: 0 inside)
    rmin2 = np.full(len(X), np.inf); inside = np.ones(len(X), bool)
    for k in range(len(f)):
        a, b = V[f[k]], V[f[(k + 1) % len(f)]]
        L = np.linalg.norm(b - a); u = (b - a) / L; mo = np.cross(u, n)
        s = (P - a) @ u
        sd = -((P - a) @ mo)
        inside &= sd >= 0
        t = np.clip(s, 0, L)
        rmin2 = np.minimum(rmin2, (s - t) ** 2 + sd ** 2)
    rmin2 = np.where(inside, 0.0, rmin2)
    R0 = np.minimum(np.sqrt(h ** 2 + rmin2), RC)
    c, c1 = Fr(R0), psi(R0)
    val = np.zeros(len(X)); gn = np.zeros(len(X)); gp = np.zeros((len(X), 3))
    for k in range(len(f)):
        a, b = V[f[k]], V[f[(k + 1) % len(f)]]
        L = np.linalg.norm(b - a); u = (b - a) / L; mo = np.cross(u, n)
        s = (P - a) @ u
        sd = -((P - a) @ mo)
        sm = np.clip(s, 0, L)
        for lo, hi in ((np.zeros_like(s), sm), (sm, np.full_like(s, L))):
            T, W = _edge_rule(lo - s, hi - s, sd, h, ng)
            T = T + s[:, None]
            rho2 = sd[:, None] ** 2 + (T - s[:, None]) ** 2
            R = np.minimum(np.sqrt(h[:, None] ** 2 + rho2), RC)
            wt = W * sd[:, None] / np.maximum(rho2, 1e-30)
            val += np.sum(wt * (Fr(R) - c[:, None]), axis=1)
            if grad:
                gn += np.sum(wt * (psi(R) - c1[:, None]), axis=1)
                gp -= np.outer(np.sum(W * psi(np.sqrt(h[:, None] ** 2 + rho2)), axis=1), mo)
    return val, gp + np.outer(h * gn, n)

# ── the face-pair form ───────────────────────────────────────────

def surface_terms(bi, bj, n_out=4, m_out=1, ng=6, cull=True):
    """U, the force and torque on i, from the face pairs, and how many face
    pairs were done and evaluations of psi_c (or F) made"""
    U = 0.0; Fo = np.zeros(3); To = np.zeros(3); pairs = 0; evals = 0
    for fi, ni, ci, ri in zip(bi.faces, bi.N, bi.fc, bi.fr):
        X, W = face_rule(bi.V, fi, n_out, m_out)
        for fj, nj, cj, rj in zip(bj.faces, bj.N, bj.fc, bj.fr):
            if cull and np.linalg.norm(ci - cj) - ri - rj >= RC: continue
            pairs += 1
            evals += len(X) * len(fj) * 7 * ng
            val, g = face_phi(X, bj.V, fj, nj, ng)
            nn = ni @ nj
            U += RHO2 * nn * (W @ val)
            Fo -= RHO2 * nn * (W @ g)
            To -= RHO2 * (np.cross(ni, nj) * (W @ val) + nn * (W @ np.cross(X - bi.c, g)))
    return U, Fo, To, pairs, evals

PHI = {'face_phi': None}
def _phi(*a, **k):
    return (face_phi2 if PHI.get('edges') else face_phi)(*a, **k)

def _pair(X, W, bi, ni, bj, fj, nj, ng):
    """one face pair by the rule X, W on i's face: U, force and torque on i"""
    val, g = _phi(X, bj.V, fj, nj, ng)
    nn = ni @ nj
    U = RHO2 * nn * (W @ val)
    F = -RHO2 * nn * (W @ g)
    T = -RHO2 * (np.cross(ni, nj) * (W @ val) + nn * (W @ np.cross(X - bi.c, g)))
    return U, F, T

def smooth_off(d, d0, d1):
    """1 below d0, 0 above d1, a quintic between; and its derivative"""
    t = np.clip((d - d0) / (d1 - d0), 0, 1)
    return 1 - t ** 3 * (10 - 15 * t + 6 * t * t), -30 * t * t * (1 - t) ** 2 / (d1 - d0)

def blended_terms(bi, bj, h0=0.7, n_out=3, ng=4, d0=1.6, d1=2.0, ng_far=3, rule=None):
    """the face pairs, each by the full rule (i's face cut into pieces no
    longer than h0, n_out x n_out points each) where near, by one point
    (its centroid) where far, blended between by how far apart the faces
    surely are, d = |c_F - c_G| - r_F - r_G (smooth: the blend's derivative
    adds to the force and torque); U, force and torque on i, face pairs done
    fully and by one point, evaluations"""
    U = 0.0; Fo = np.zeros(3); To = np.zeros(3); nfull = nfar = 0; evals = 0
    for fi, ni, ci, ri in zip(bi.faces, bi.N, bi.fc, bi.fr):
        el = max(np.linalg.norm(bi.V[fi[k]] - bi.V[fi[(k + 1) % len(fi)]]) for k in range(len(fi)))
        m = max(1, int(np.ceil(max(el, ri) / h0)))
        X, W = face_rule(bi.V, fi, n_out, m) if rule is None else face_rule2(bi.V, fi, rule, h0)
        X1, W1 = ci[None, :], np.array([W.sum()])
        for fj, nj, cj, rj in zip(bj.faces, bj.N, bj.fc, bj.fr):
            dc = ci - cj; L = np.linalg.norm(dc)
            d = L - ri - rj
            if d >= RC: continue
            w, dw = smooth_off(d, d0, d1)
            if w > 0:
                un, fn, tn = _pair(X, W, bi, ni, bj, fj, nj, ng); nfull += 1; evals += len(X) * len(fj) * 7 * ng
            if w < 1:
                uf, ff, tf = _pair(X1, W1, bi, ni, bj, fj, nj, ng_far); nfar += 1; evals += len(fj) * 7 * ng_far
            if w >= 1:
                U += un; Fo += fn; To += tn
            elif w <= 0:
                U += uf; Fo += ff; To += tf
            else:
                e = dc / L
                du = un - uf
                U += uf + w * du
                Fo += ff + w * (fn - ff) - du * dw * e
                To += tf + w * (tn - tf) - du * dw * np.cross(ci - bi.c, e)
    return U, Fo, To, nfull, nfar, evals

def fd_blended(bi, bj, eps=1e-5, **kw):
    F = np.zeros(3); T = np.zeros(3)
    for k in range(3):
        e = np.eye(3)[k]
        F[k] = -(blended_terms(bi.moved(e * eps), bj, **kw)[0] - blended_terms(bi.moved(-e * eps), bj, **kw)[0]) / (2 * eps)
        T[k] = -(blended_terms(_turned(bi, e, eps), bj, **kw)[0] - blended_terms(_turned(bi, e, -eps), bj, **kw)[0]) / (2 * eps)
    return F, T

def fd_force_torque(bi, bj, eps=1e-5, **kw):
    F = np.zeros(3); T = np.zeros(3)
    for k in range(3):
        e = np.eye(3)[k]
        F[k] = -(surface_terms(bi.moved(e * eps), bj, **kw)[0] - surface_terms(bi.moved(-e * eps), bj, **kw)[0]) / (2 * eps)
        # (turning i about its centre)
        T[k] = -(surface_terms(_turned(bi, e, eps), bj, **kw)[0] - surface_terms(_turned(bi, e, -eps), bj, **kw)[0]) / (2 * eps)
    return F, T

def _turned(b, axis, t):
    return b.moved((0, 0, 0), rot(axis, t))

# ── checks ───────────────────────────────────────────────────────

def configs():
    rng = np.random.default_rng(1)
    out = []
    a = Body('cube')
    out.append(('cubes face to face, gap 1.1', a, Body('cube', (2 + 1.1, 0, 0))))
    out.append(('cubes face to face, gap 1.0, offset', a, Body('cube', (3.0, 0.7, 0.4))))
    out.append(('cubes, random turn, gap 1.1', a, placed_at(a, 'cube', random_rot(rng), rng.normal(size=3), 1.1)))
    t = Body('tetrahedron', R=random_rot(rng))
    out.append(('tetrahedron and octahedron, gap 1.2', t, placed_at(t, 'octahedron', random_rot(rng), rng.normal(size=3), 1.2)))
    s = Body('snub cube', R=random_rot(rng))
    out.append(('snub cubes, gap 1.1', s, placed_at(s, 'snub cube', random_rot(rng), rng.normal(size=3), 1.1)))
    return out

if __name__ == '__main__':
    print('psi_c: a %.6g b %.6g c %.6g; phi_c - phi_LJ = %.4g - %.4g r^2 (at 1: %.4g, at rc: %.4g)'
          % (CA, CB, CC, -6 * CB, 20 * CC, -6 * CB - 20 * CC, -6 * CB - 20 * CC * RC ** 2))
    print('phi_c at rc^-: %.3g; psi_c(rc^-) %.3g' % (phi(RC - 1e-9), psi(RC - 1e-9)))
    which = sys.argv[1:] or ['all']
    for name, bi, bj in configs():
        print('\n==', name, ' least distance %.4f' % min_dist(bi, bj))
        t0 = time.time()
        U, F, T, pairs, ev = surface_terms(bi, bj, n_out=6, m_out=2, ng=8)
        t1 = time.time()
        Ff, Tf = fd_force_torque(bi, bj, n_out=6, m_out=2, ng=8)
        print('  surface: U %.6f  (%d face pairs of %d; %.2fs)' % (U, pairs, len(bi.faces) * len(bj.faces), t1 - t0))
        print('  F %s  FD %s' % (np.round(F, 5), np.round(Ff, 5)))
        print('  T %s  FD %s' % (np.round(T, 5), np.round(Tf, 5)))
        _, _, _, p2, _ = surface_terms(bi, bj, n_out=2, cull=False)
        Un = surface_terms(bi, bj, n_out=6, m_out=2, ng=8, cull=False)[0]
        print('  unculled: U %.6f (%d face pairs)' % (Un, p2))
        if 'vol' in which or 'all' in which:
            for n, m in ((4, 2), (4, 4)):
                t0 = time.time()
                Uv = volume_energy(bi, bj, n, m)
                print('  volume (%d x %d): U %.6f  (%.1fs)' % (n, m, Uv, time.time() - t0))
