"""The eyes: wet balls behind the lids, not painted marbles.

A real eye reads as alive because of four things, and each is built here: the cornea bulges and carries a small sharp highlight
(clear coat over smooth geometry), the iris lies deeper and catches the light on its far side (a hollow normal map under that
coat), the lids throw a soft shadow over the ball (painted from this person's own lid edges), and nothing is pure white: the ball
greys and reddens towards the corners. A thin wet line closes the joint between ball and lower lid.
"""
from functools import lru_cache

import numpy as np

import body as human
from body import N, base_mesh, step, unit, unpose
from parts import Material, Part
from skin import blur, linear, noise, srgb

SIZE = 512
REACH = np.radians(78)                                            # the ball is built this far round from the middle of the pupil
IRIS = .0059                                                      # metres: every adult's iris has nearly the same size


@lru_cache(None)
def rims():
    """The points along the edge of each eye opening, in order: {'l': ..., 'r': ...}."""
    v, f = base_mesh()[0], human.skin_faces()[0]
    edge = np.sort(np.concatenate([f[:, [i, (i + 1) % 4]] for i in range(4)]), 1)
    pair, count = np.unique(edge, axis=0, return_counts=True)
    ring = np.unique(pair[count == 1])
    out = {}
    for s, sg in (('l', 1), ('r', -1)):
        p = ring[(v[ring, 1] > 7) & (sg * v[ring, 0] > 0)]
        d = v[p] - v[p].mean(0)
        out[s] = p[np.argsort(np.arctan2(d[:, 1], sg * d[:, 0]))]  # from the outer corner over the upper lid to the inner one
    return out


def lid_lines(person, s, middle):
    """The upper and lower edge of the eye opening seen from the front: two functions of x (metres from the pupil, + is outwards),
    and the x of both corners."""
    d = (person.design[rims()[s]] - middle) * [1 if s == 'l' else -1, 1, 1]
    inner, outer = d[:, 0].argmin(), d[:, 0].argmax()
    level = lambda x: np.interp(x, sorted((d[inner, 0], d[outer, 0])), (d[inner, 1], d[outer, 1]))
    above = d[:, 1] > level(d[:, 0]) + 1e-5
    ends = np.array([d[inner], d[outer]])
    up, low = (np.concatenate([ends, d[k]]) for k in (above, ~above))
    up, low = (e[np.argsort(e[:, 0])] for e in (up, low))
    return (lambda x: np.interp(x, up[:, 0], up[:, 1])), (lambda x: np.interp(x, low[:, 0], low[:, 1])), (ends[0, 0], ends[1, 0])


def balls(person):
    """Centre and radius of both eyeballs in the design pose: MakeHuman's own, moved up or down until the pupil sits a little
    above the middle of the opening, as in a calm look straight ahead, and sized to touch the lids from behind."""
    middle = {s: person.landmarks[f'eye_{s}'] for s in 'lr'}
    up, low = np.mean([[line(0) for line in lid_lines(person, s, middle[s])[:2]] for s in 'lr'], 0)
    shift = np.array([0, np.clip(up - .42 * (up - low), -.002, .002), 0])
    return {s: (m + shift, np.percentile(np.linalg.norm(person.design[rims()[s]] - m - shift, axis=1), 35)) for s,
            m in middle.items()}


def paint(person, look):
    """Colour and normal map of an eye, seen from the front (x outwards): one picture, the right eye wears it mirrored."""
    eyes = balls(person)
    radius = np.mean([r for _, r in eyes.values()])
    half = radius * np.sin(REACH)
    y, x = (np.mgrid[:SIZE, :SIZE] + .5) / SIZE * 2 - 1
    x, y = x * half, -y * half
    r, turn = np.hypot(x, y), np.arctan2(y, x)
    ring = r / IRIS
    flat = np.stack([x, y, np.zeros_like(x)], -1).reshape(-1, 3).astype(np.float32)
    grain = lambda size, seed, n=1: noise(flat, size, seed, n).reshape(x.shape)

    # white of the eye: warm grey, redder with fine veins towards the corners
    white = np.tile(np.log(linear(np.array(look['white']) / 255.)), (SIZE, SIZE, 1))
    corner = step((np.abs(x) - .0062) / .0062)
    inner = step((-x - .0095) / .003)
    vein = np.clip(1 - np.abs(grain(.0022, 3, 2)) / .07, 0, 1) * step((np.abs(x) - .006) / .004) * step(.5 + grain(.004, 5))
    white -= (corner * .30 + inner * .38 + vein * .22 + .04 * grain(.002, 8))[..., None] * [.35, 1., 1.]
    white -= (.18 * np.exp(-((ring - 1.05) / .12) ** 2))[..., None] * [1, .9, .75]

    # iris: fibres that run to the pupil, a lighter collar round it, a dark rim
    spokes = np.stack([np.cos(turn) * .02, np.sin(turn) * .02, ring * .0022], -1).reshape(-1, 3).astype(np.float32)
    fibre = noise(spokes, .0016, 11, 3).reshape(x.shape) + .6 * noise(spokes * [2.3, 2.3, .8], .0014, 12).reshape(x.shape)
    base, collar = (np.log(linear(np.array(look[k]) / 255.)) for k in ('iris', 'collar'))
    near = np.exp(-((ring - .46) / .13) ** 2)
    iris = base + near[..., None] * (collar - base) * .8 + (.42 * fibre)[..., None]
    iris -= (1.25 * step((ring - .74) / .27) + .1 * grain(.0012, 14))[..., None]
    # light falls through the cornea onto the lower half
    iris += (.34 * step(.5 - y / IRIS * .75 - .1 * x / IRIS) - .22)[..., None]
    pupil = step((look['pupil'] - ring) / .07 + .5)[..., None]
    iris = iris * (1 - pupil) + np.log(.004) * pupil
    inside = step((1.02 - ring) / .13 + .5)[..., None]
    colour = white * (1 - inside) + iris * inside

    # the lids' shadow, soft and deep above, thin below, closed in the corners
    lines_ = [lid_lines(person, s, eyes[s][0]) for s in 'lr']
    top, low = (np.mean([l[k](x) for l in lines_], 0) for k in (0, 1))
    ends = np.mean([l[2] for l in lines_], 0)
    shade = 1.25 * np.exp(-(np.clip(top - y, 0, None) / .0036) ** 1.5) + .5 * np.exp(-np.clip(y - low, 0, None) / .0012)
    shade += .8 * np.exp(-np.clip(np.minimum(x - ends[0], ends[1] - x), 0, None) / .0022)
    colour = colour - (np.minimum(shade, 1.7) * look['shade'])[..., None] * [.80, .97, 1.]
    colour = np.where(((y > top + .0006) | (y < low - .0006))[..., None], colour - .5, colour)

    # an unused corner of the picture: the wet edge of the lower lid
    corner_ = (np.maximum(np.abs(x), np.abs(y)) > half * .93) & (x < 0) & (y > 0)
    colour[corner_] = np.log(linear(np.array(look['wet']) / 255.))

    # the iris is a shallow bowl under the cornea
    depth = step((1.0 - ring) / .10) * step((ring - .25) / .2)
    tilt = -.42 * depth
    bump = blur((fibre * inside[..., 0]).astype(np.float32), 1) * .000035
    gx, gy = np.gradient(bump, half * 2 / SIZE, axis=1), -np.gradient(bump, half * 2 / SIZE, axis=0)
    normal = unit(np.stack([tilt * x / np.maximum(r, 1e-6) - gx, tilt * y / np.maximum(r, 1e-6) - gy, np.ones_like(x)], -1))
    as8 = lambda a: np.clip(np.round(a * 255), 0, 255).astype(np.uint8)
    return as8(srgb(np.exp(colour))), as8(normal * .5 + .5)


def ball(around=20, rings=(.12, .24, .34, .42, .49, .56, .70, .88, 1.)):
    """A cap in unit size: directions (x, y, z forward), rings as shares of REACH, and its triangles."""
    a = np.arange(around) / around * 2 * np.pi
    points = [np.zeros((1, 2))] + [np.stack([np.cos(a), np.sin(a)], 1) * r * REACH for r in rings]
    p = np.concatenate(points)
    t = [(0, 1 + k, 1 + (k + 1) % around) for k in range(around)]
    for i in range(len(rings) - 1):
        for k in range(around):
            a0, a1, b0, b1 = (1 + (i + j) * around + (k + d) % around for j in (0, 1) for d in (0, 1))
            t += [(a0, b0, b1), (a0, b1, a1)]
    angle = np.linalg.norm(p, axis=1)
    way = p / np.maximum(angle, 1e-9)[:, None]
    return np.c_[way * np.sin(angle)[:, None], np.cos(angle)], np.array(t)


def build(person, look=None):
    """-> ([Part], {name: Material}) for both eyes and the wet lines along the lower lids. look: the recipe's `eyes` settings."""
    look = dict(iris=(74, 48, 30), collar=(120, 82, 48), white=(176, 163, 152), wet=(150, 96, 84), pupil=.36, shade=1., down=0.,
                inwards=1.5) | (look or {})
    colour, normal = paint(person, look)
    shape, tris = ball()
    points, normals, uv, faces, count = [], [], [], [], 0
    for s, sg in (('l', 1), ('r', -1)):
        middle, radius = balls(person)[s]
        angle = np.arccos(np.clip(shape[:, 2], -1, 1))
        edge = np.arcsin(IRIS / radius)
        bulge = .0011 * step(1.18 - angle / edge + .18) * np.sqrt(np.clip(1 - (angle / (1.35 * edge)) ** 2, 0, 1))
        local = shape * (radius + bulge)[:, None]
        yaw, pitch = np.radians(-sg * look['inwards']), np.radians(look['down'])
        turn = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]]) @ np.array(
            [[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
        p = local @ turn.T
        t = tris
        half = radius * np.sin(REACH)
        n = unit(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]))
        smooth = np.zeros_like(p)
        for k in range(3):
            np.add.at(smooth, t[:, k], n)
        points.append(middle + p)
        normals.append(unit(smooth))
        uv.append(np.c_[sg * shape[:, 0] * radius / half * .5 + .5, .5 - shape[:, 1] * radius / half * .5])
        faces.append(t + count)
        count += len(p)
        # wet line: from the lower lid's edge up onto the ball
        rim = person.design[rims()[s]]
        d = (rim - middle) * [sg, 1, 1]
        low = np.flatnonzero(d[:, 1] < np.interp(d[:, 0], (d[:, 0].min(), d[:, 0].max()),
                                                 (d[d[:, 0].argmin(), 1], d[d[:, 0].argmax(), 1])) + 1e-5)
        low = low[np.argsort(d[low, 0])]
        a = rim[low]
        b = a + [0, .0008, 0]
        b = middle + unit(b - middle) * (radius + .00012)
        strip = np.concatenate([a, b])
        k, m = np.arange(len(a) - 1), len(a)
        t = np.concatenate([np.stack([k, k + 1, k + m], 1), np.stack([k + 1, k + m + 1, k + m], 1)])
        t = t if sg > 0 else t[:, ::-1]
        points.append(strip)
        normals.append(np.tile(unit(np.array([0, .75, .65])), (len(strip), 1)))
        uv.append(np.tile([[.015, .015]], (len(strip), 1)))
        faces.append(t + count)
        count += len(strip)
    points, normals, uv, faces = (np.concatenate(a) for a in (points, normals, uv, faces))
    joints, weights = np.zeros((len(points), 4), np.uint8), np.zeros((len(points), 4))
    joints[:, 0], weights[:, 0] = N['Head'], 1
    rest, turned = unpose(points, joints, weights, person.design_world, normals)
    coat = {'KHR_materials_clearcoat': {'clearcoatFactor': .65, 'clearcoatRoughnessFactor': .05},
            'KHR_materials_specular': {'specularFactor': .5}}
    return [Part('Eyes', rest, faces, joints, weights, 'eyes', uv=uv, normals=turned, kind='eyes')], {
        'eyes': Material(color=colour, normal=normal, roughness=.38, extensions=coat, quality=92)}
