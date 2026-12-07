# Which body triangles the torso round replaces: the old cuirass (spine / clavicle), the old belt and
# skirt (pelvis, and the hip panels weighted to the thighs), and the helmet + mask (Head / neck)
# when a new head is supplied. The two sheathed swords are pelvis-weighted too but must be KEPT: they
# are found as two straight thin lines through the far-out pelvis points.
import numpy as np

def sword_mask(V, dom, pelvis_y):
    far = (dom == 'pelvis') & (np.hypot(V[:, 0], V[:, 2] + 0.05) > 0.27) & (V[:, 1] < pelvis_y + 0.15)
    P = V[far]; lines = []
    rest = P.copy(); rng = np.random.default_rng(3)
    for _ in range(2):
        best = None
        for _ in range(400):
            a, b = rest[rng.integers(len(rest), size=2)]
            d = b - a; L = np.linalg.norm(d)
            if L < 0.15: continue
            d /= L
            r = np.linalg.norm(np.cross(rest - a, d), axis=1)
            inl = r < 0.03
            if best is None or inl.sum() > best[0]: best = (inl.sum(), a, d)
        _, a, d = best
        r = np.linalg.norm(np.cross(rest - a, d), axis=1)
        lines.append((a, d)); rest = rest[r >= 0.03]
        if len(rest) < 20: break
    keep = np.zeros(len(V), bool)
    for a, d in lines:
        r = np.linalg.norm(np.cross(V - a, d), axis=1)
        keep |= (r < 0.042) & np.isin(dom, ['pelvis', 'thigh_l', 'thigh_r', 'spine_01'])
    return keep, lines

def select(V, J, Wt, T, names, sk, with_head=False):
    dom = np.array([names[d] for d in J[np.arange(len(J)), Wt.argmax(1)]])
    torso = np.isin(dom, ['spine_01', 'spine_02', 'spine_03', 'clavicle_l', 'clavicle_r'])
    pelvis = dom == 'pelvis'
    # hip panels: thigh-weighted points above mid-thigh that sit well out from the thigh bone
    skirt = np.zeros(len(V), bool)
    for s in 'lr':
        a, b = sk[f'thigh_{s}'], sk[f'calf_{s}']; d = (b - a) / np.linalg.norm(b - a)
        r = np.linalg.norm(np.cross(V - a, d), axis=1); t = (V - a) @ d
        skirt |= (dom == f'thigh_{s}') & (t < 0.30) & (r > 0.105)
    sword, lines = sword_mask(V, dom, sk['pelvis'][1])
    remove_v = (torso | pelvis | skirt) & ~sword
    if with_head: remove_v |= np.isin(dom, ['Head', 'neck_01'])
    tri_remove = remove_v[T].all(1)
    return tri_remove, dict(torso=torso, pelvis=pelvis, skirt=skirt, sword=sword, lines=lines)
