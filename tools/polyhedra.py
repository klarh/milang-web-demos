"""Writes shapes3d/solids.mi: the Platonic and Archimedean solids (and a
few others: prisms, a pyramid) as
milang data, each in its principal frame and of volume 8 (as a 2 x 2 x 2
cube), for the 3D demo.

    python tools/polyhedra.py

Each solid: its vertices (from the usual coordinates), its faces (the
convex hull's, coplanar triangles merged; vertices counterclockwise seen
from outside), its edges (vertex a, vertex b, the face on each side), the
faces around each vertex in order (to round its corner), its principal
moments of inertia (a unit of mass, uniform density), its circumradius,
surface area, the attractive energy of two touching face to face (its
largest faces; see face_bond: the demo scales attraction by it, so faces
bond alike), and integral of mean curvature (the sum over edges of
length times exterior angle, over 2), so that its volume rounded by r is
V + A r + M r^2 + 4/3 pi r^3 (Steiner)."""
import itertools, os
import numpy as np
from scipy.spatial import ConvexHull

phi = (1 + 5 ** 0.5) / 2
s2 = 2 ** 0.5
trib = 1.8392867552141612  # the tribonacci constant

def signs(v, parity=None):
    """v with each nonzero coordinate's sign flipped every way (parity:
    'even'/'odd' number of minus signs among the nonzero ones, or all)"""
    out = []
    idx = [k for k, x in enumerate(v) if x != 0]
    for flips in itertools.product([1, -1], repeat=len(idx)):
        if parity is not None:
            minus = sum(1 for f in flips if f < 0)
            if (minus % 2 == 0) != (parity == 'even'):
                continue
        w = list(v)
        for k, f in zip(idx, flips):
            w[k] *= f
        out.append(tuple(w))
    return out

def even_perms(v):
    a, b, c = v
    return [(a, b, c), (b, c, a), (c, a, b)]

def odd_perms(v):
    a, b, c = v
    return [(b, a, c), (a, c, b), (c, b, a)]

def all_perms(v):
    return list(set(itertools.permutations(v)))

def cloud(*groups):
    pts = []
    for g in groups:
        pts.extend(g)
    a = np.unique(np.round(np.array(pts, float), 9), axis=0)
    return a

def perms_signs(v, perms=all_perms, parity=None):
    return [q for p in perms(v) for q in signs(p, parity)]

def snub_cube():
    t = trib
    pts = []
    for p in even_perms((1, 1 / t, t)):
        pts += [q for q in signs(p) if sum(1 for x in q if x > 0) % 2 == 0]
    for p in odd_perms((1, 1 / t, t)):
        pts += [q for q in signs(p) if sum(1 for x in q if x > 0) % 2 == 1]
    return cloud(pts)

def snub_dodecahedron():
    """the orbit of one vertex, (2 alpha, 2, 2 beta), under the icosahedral
    rotations: alpha = xi - 1/xi, beta = xi phi + phi^2 + phi / xi, xi
    the real root of xi^3 - 2 xi = phi"""
    from scipy.spatial.transform import Rotation
    xi = np.real([r for r in np.roots([1, 0, -2, -phi]) if abs(r.imag) < 1e-12][0])
    a = xi - 1 / xi
    b = xi * phi + phi ** 2 + phi / xi
    seed = np.array([2 * a, 2, 2 * b])
    # (the group's axes as scipy places them: the seed's coordinates are
    # for the icosahedron with vertices at even permutations of (0, +-1,
    # +-phi), so the group is turned to that one's)
    G = Rotation.create_group('I')
    ico = cloud(perms_signs((0, 1, phi), even_perms))
    best = None
    for R0 in [Rotation.identity()] + list(Rotation.create_group('O')) + [Rotation.from_euler('z', 90, degrees=True)]:
        g = R0 * G * R0.inv()
        img = g.apply(ico[0])
        ok = all(np.min(np.linalg.norm(ico - x, axis=1)) < 1e-6 for x in img)
        if ok:
            best = g; break
    assert best is not None
    # (the seed made exact: the direction whose five nearest images are
    # all as far from it, as a snub's are, found from the formula's)
    from scipy.optimize import minimize
    def spread(x):
        u = np.array([np.cos(x[0]) * np.sin(x[1]), np.sin(x[0]) * np.sin(x[1]), np.cos(x[1])])
        d = np.sort(np.linalg.norm(best.apply(u) - u, axis=1))[1:6]
        return np.var(d) / np.mean(d) ** 2
    u0 = seed / np.linalg.norm(seed)
    x0 = [np.arctan2(u0[1], u0[0]), np.arccos(u0[2])]
    r = minimize(spread, x0, method='Nelder-Mead', options=dict(xatol=1e-13, fatol=1e-28, maxiter=20000))
    assert r.fun < 1e-16, r
    x = r.x
    u = np.array([np.cos(x[0]) * np.sin(x[1]), np.sin(x[0]) * np.sin(x[1]), np.cos(x[1])])
    return cloud(best.apply(u))

def prism(n):
    """the uniform n-gonal prism: edges all 1"""
    R = 1 / (2 * np.sin(np.pi / n))
    return cloud([(R * np.cos(2 * np.pi * k / n), R * np.sin(2 * np.pi * k / n), z) for k in range(n) for z in (-0.5, 0.5)])

def square_pyramid():
    """Johnson's J1: a square base and four equilateral triangles"""
    return cloud([(x, y, 0.0) for x in (-0.5, 0.5) for y in (-0.5, 0.5)] + [(0.0, 0.0, 2 ** -0.5)])

SOLIDS = [
    ("tetrahedron", lambda: cloud(signs((1, 1, 1), 'even')), (4, 6, 4)),
    ("cube", lambda: cloud(signs((1, 1, 1))), (8, 12, 6)),
    ("octahedron", lambda: cloud(perms_signs((1, 0, 0))), (6, 12, 8)),
    ("dodecahedron", lambda: cloud(signs((1, 1, 1)), perms_signs((0, 1 / phi, phi), even_perms)), (20, 30, 12)),
    ("icosahedron", lambda: cloud(perms_signs((0, 1, phi), even_perms)), (12, 30, 20)),
    ("truncated tetrahedron", lambda: cloud(perms_signs((3, 1, 1), all_perms, 'even')), (12, 18, 8)),
    ("cuboctahedron", lambda: cloud(perms_signs((1, 1, 0))), (12, 24, 14)),
    ("truncated cube", lambda: cloud(perms_signs((s2 - 1, 1, 1))), (24, 36, 14)),
    ("truncated octahedron", lambda: cloud(perms_signs((0, 1, 2))), (24, 36, 14)),
    ("rhombicuboctahedron", lambda: cloud(perms_signs((1, 1, 1 + s2))), (24, 48, 26)),
    ("truncated cuboctahedron", lambda: cloud(perms_signs((1, 1 + s2, 1 + 2 * s2))), (48, 72, 26)),
    ("snub cube", snub_cube, (24, 60, 38)),
    ("icosidodecahedron", lambda: cloud(perms_signs((0, 0, phi)), perms_signs((0.5, phi / 2, phi ** 2 / 2), even_perms)), (30, 60, 32)),
    ("truncated dodecahedron", lambda: cloud(perms_signs((0, 1 / phi, 2 + phi), even_perms), perms_signs((1 / phi, phi, 2 * phi), even_perms),
                                             perms_signs((phi, 2, phi + 1), even_perms)), (60, 90, 32)),
    ("truncated icosahedron", lambda: cloud(perms_signs((0, 1, 3 * phi), even_perms), perms_signs((1, 2 + phi, 2 * phi), even_perms),
                                            perms_signs((phi, 2, phi ** 3), even_perms)), (60, 90, 32)),
    ("rhombicosidodecahedron", lambda: cloud(perms_signs((1, 1, phi ** 3), even_perms), perms_signs((phi ** 2, phi, 2 * phi), even_perms),
                                             perms_signs((2 + phi, 0, phi ** 2), even_perms)), (60, 120, 62)),
    ("truncated icosidodecahedron", lambda: cloud(perms_signs((1 / phi, 1 / phi, 3 + phi), even_perms), perms_signs((2 / phi, phi, 1 + 2 * phi), even_perms),
                                                  perms_signs((1 / phi, phi ** 2, 3 * phi - 1), even_perms), perms_signs((2 * phi - 1, 2, 2 + phi), even_perms),
                                                  perms_signs((phi, 3, 2 * phi), even_perms)), (120, 180, 62)),
    ("snub dodecahedron", snub_dodecahedron, (60, 150, 92)),
    # (not isotropic: their principal moments differ)
    ("triangular prism", lambda: prism(3), (6, 9, 5)),
    ("hexagonal prism", lambda: prism(6), (12, 18, 8)),
    ("square pyramid", square_pyramid, (5, 8, 5)),
]

def faces_of(P):
    hull = ConvexHull(P)
    planes = {}
    for simplex, eq in zip(hull.simplices, hull.equations):
        key = tuple(np.round(eq, 6))
        planes.setdefault(key, set()).update(simplex.tolist())
    faces = []
    for key, vs in planes.items():
        n = np.array(key[:3]); n /= np.linalg.norm(n)
        vs = list(vs)
        c = P[vs].mean(0)
        u = P[vs[0]] - c; u /= np.linalg.norm(u)
        w = np.cross(n, u)
        ang = [np.arctan2((P[v] - c) @ w, (P[v] - c) @ u) for v in vs]
        faces.append([v for _, v in sorted(zip(ang, vs))])  # CCW about n (outward)
    return faces

def volume_inertia(P, faces):
    """volume, centroid and inertia tensor (about the centroid, a unit of
    mass) of the solid, by tetrahedra from the origin to fan triangles"""
    V = 0.0; C = np.zeros(3); S = np.zeros((3, 3))  # S: second moment int x x^T
    for f in faces:
        for k in range(1, len(f) - 1):
            a, b, c = P[f[0]], P[f[k]], P[f[k + 1]]
            v = np.dot(a, np.cross(b, c)) / 6
            V += v; C += v * (a + b + c) / 4
            # int over the tetrahedron (0, a, b, c) of x x^T
            M = np.outer(a, a) + np.outer(b, b) + np.outer(c, c)
            s = a + b + c
            S += v / 20 * (M + np.outer(s, s))
    C /= V
    S = S / V - np.outer(C, C)
    I = np.trace(S) * np.eye(3) - S
    return V, C, I

def solid(name, P, expect):
    faces = faces_of(P)
    V, C, I = volume_inertia(P, faces)
    P = (P - C) * (8.0 / V) ** (1 / 3)
    V, C, I = volume_inertia(P, faces)
    w, R = np.linalg.eigh(I)
    if w[-1] - w[0] < 1e-9 * w[-1]:
        R = np.eye(3)  # isotropic: any frame is principal; keep this one
    elif np.linalg.det(R) < 0:
        R[:, 0] *= -1
    P = P @ R
    V, C, I = volume_inertia(P, faces)
    assert abs(V - 8) < 1e-9 and np.abs(I - np.diag(np.diag(I))).max() < 1e-9 * np.abs(I).max(), name
    nv, ne, nf = len(P), sum(len(f) for f in faces) // 2, len(faces)
    assert (nv, ne, nf) == expect, (name, (nv, ne, nf), expect)
    # edges, each once: a b, the face on its left (going a to b, seen from
    # outside: the face whose loop runs a -> b) and on its right
    left = {}
    for fi, f in enumerate(faces):
        for k in range(len(f)):
            left[(f[k], f[(k + 1) % len(f)])] = fi
    edges = [(a, b, left[(a, b)], left[(b, a)]) for (a, b) in left if a < b]
    lens = [np.linalg.norm(P[a] - P[b]) for a, b, _, _ in edges]
    assert max(lens) - min(lens) < 1e-6 * max(lens), (name, 'edges', min(lens), max(lens))
    normals = []
    for f in faces:
        n = np.cross(P[f[1]] - P[f[0]], P[f[2]] - P[f[0]]); normals.append(n / np.linalg.norm(n))
    # the faces around each vertex, in order (counterclockwise seen from
    # outside): from a face f with the vertex at k, the next is the face
    # on the far side of f's edge into the vertex
    rings = []
    for v in range(nv):
        f0 = next(fi for fi, f in enumerate(faces) if v in f)
        ring = [f0]
        while True:
            f = faces[ring[-1]]; k = f.index(v)
            prev = f[(k - 1) % len(f)]
            nxt = left[(v, prev)]
            if nxt == f0: break
            ring.append(nxt)
        rings.append(ring)
    area = sum(0.5 * np.linalg.norm(sum(np.cross(P[f[k]], P[f[(k + 1) % len(f)]]) for k in range(len(f)))) for f in faces)
    meanc = sum(0.5 * L * np.arccos(np.clip(normals[fl] @ normals[fr], -1, 1)) for L, (_, _, fl, fr) in zip(lens, edges))
    circ = np.linalg.norm(P, axis=1).max()
    d = dict(name=name, verts=P, faces=faces, edges=edges, rings=rings, moments=np.diag(I), area=area, meanc=meanc, circ=circ)
    d['bond'] = face_bond(d)
    return d

RC = 2.5
RMIN = 2 ** (1 / 6)

def lj(r):
    return 4 * (r ** -12 - r ** -6)

def u_att(r):
    """LJ's attractive part (WCA's split): -1 within its minimum, LJ beyond,
    shifted to 0 at RC"""
    r = np.asarray(r, float)
    return np.where(r < RMIN, -1.0, lj(np.maximum(r, RMIN))) * (r < RC) - lj(RC) * (r < RC)

def nearest_on_face(p, P, f, n):
    """the nearest point to p of the convex face f (counterclockwise about
    n): p's foot on its plane if within it, else the nearest of its edges'"""
    c = P[f[0]]
    x = p - n * np.dot(n, p - c)
    inside, best, bd = True, None, np.inf
    for k in range(len(f)):
        a, b = P[f[k]], P[f[(k + 1) % len(f)]]
        ab = b - a
        if np.dot(np.cross(ab, x - a), n) < 0: inside = False
        t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
        q = a + t * ab
        if np.dot(p - q, p - q) < bd: best, bd = q, np.dot(p - q, p - q)
    return x if inside else best

def seg_dist(p1, q1, p2, q2):
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f, c, b = d1 @ d1, d2 @ d2, d2 @ r, d1 @ r, d1 @ d2
    den = a * e - b * b
    s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-6 * a * e else 0.0
    t = (b * s + f) / e
    if t < 0: s, t = np.clip(-c / a, 0, 1), 0.0
    elif t > 1: s, t = np.clip((b - c) / a, 0, 1), 1.0
    return np.linalg.norm(p1 + d1 * s - p2 - d2 * t)

def dem_att(Pi, Pj, faces, edges):
    """the DEM model's attractive energy between bodies of vertices Pi and
    Pj (each the same solid): each vertex against each face, both ways,
    and each pair of edges"""
    def normals(P):
        return [np.cross(P[f[1]] - P[f[0]], P[f[2]] - P[f[0]]) / np.linalg.norm(np.cross(P[f[1]] - P[f[0]], P[f[2]] - P[f[0]])) for f in faces]
    ni, nj = normals(Pi), normals(Pj)
    u = 0.0
    for A, B, nB in ((Pi, Pj, nj), (Pj, Pi, ni)):
        for p in A:
            for f, n in zip(faces, nB):
                u += u_att(np.linalg.norm(p - nearest_on_face(p, B, f, n)))
    for a, b, _, _ in edges:
        for c, d, _, _ in edges:
            u += u_att(seg_dist(Pi[a], Pi[b], Pj[c], Pj[d]))
    return float(u)

def face_bond(d):
    """the attractive energy of two of the solid touching face to face (its
    largest face, the other's turned over onto it: a half turn about the
    line from the face's centre to its first vertex), the faces RMIN
    apart"""
    P, faces = d['verts'], d['faces']
    areas = [0.5 * np.linalg.norm(sum(np.cross(P[f[k]], P[f[(k + 1) % len(f)]]) for k in range(len(f)))) for f in faces]
    f = faces[int(np.argmax(np.round(areas, 9)))]
    c = P[f].mean(0)
    n = np.cross(P[f[1]] - P[f[0]], P[f[2]] - P[f[0]]); n /= np.linalg.norm(n)
    u = P[f[0]] - c; u /= np.linalg.norm(u)
    R = 2 * np.outer(u, u) - np.eye(3)   # a half turn about u
    Pj = c + (P - c) @ R.T + n * RMIN
    return dem_att(P, Pj, faces, d['edges'])

def num(x):
    x = float(x)
    s = repr(round(x, 12))
    if 'e' in s: s = '%.12f' % x
    if '.' not in s: s += '.0'
    return '(0.0 - %s)' % s[1:] if s.startswith('-') else s

def mi(d):
    vs = ', '.join('[%s]' % ', '.join(num(c) for c in v) for v in d['verts'])
    fs = ', '.join('[%s]' % ', '.join(str(i) for i in f) for f in d['faces'])
    es = ', '.join('[%s]' % ', '.join(str(i) for i in e) for e in d['edges'])
    rs = ', '.join('[%s]' % ', '.join(str(i) for i in r) for r in d['rings'])
    ms = ', '.join(num(x) for x in d['moments'])
    return ('(name = "%s"; verts = [%s]; faces = [%s]; edges = [%s]; rings = [%s]; moments = [%s]; area = %s; meanc = %s; circ = %s; bond = %s)'
            % (d['name'], vs, fs, es, rs, ms, num(d['area']), num(d['meanc']), num(d['circ']), num(d['bond'])))

if __name__ == '__main__':
    out = [solid(n, f(), e) for n, f, e in SOLIDS]
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, '..', 'shapes3d', 'solids.mi')
    with open(path, 'w') as fh:
        fh.write('-- solids: the Platonic and Archimedean solids (and some prisms and a\n-- pyramid), each in its principal frame\n'
                 '-- and of volume 8 (written by tools/polyhedra.py: see there)\n\n'
                 ''.join('_s%d = %s\n' % (k, mi(d)) for k, d in enumerate(out))
                 + '\nsolids = [' + ', '.join('_s%d' % k for k in range(len(out))) + ']\n')
    for d in out:
        print('%-28s V %3d F %3d  I %s  circ %.3f  bond %.2f' % (d['name'], len(d['verts']), len(d['faces']), np.round(d['moments'], 4), d['circ'], d['bond']))
