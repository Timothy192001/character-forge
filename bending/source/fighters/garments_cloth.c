/* The tailor's machine: hangs cloth on a body, and measures and thins out meshes. Called from garments_cloth.py, which
   compiles it on the fly. Only needed to CHANGE the clothes: the finished drapes are kept in cache/.

   Everything is double, metres, points as x y z. Meshes are triangles, counter-clockwise seen from outside. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef double real;
typedef long long i64;
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
static inline real dot(const real *a, const real *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static inline void sub(const real *a, const real *b, real *o) { o[0] = a[0] - b[0], o[1] = a[1] - b[1], o[2] = a[2] - b[2]; }
static inline void cross(const real *a, const real *b, real *o) {
  o[0] = a[1] * b[2] - a[2] * b[1], o[1] = a[2] * b[0] - a[0] * b[2], o[2] = a[0] * b[1] - a[1] * b[0];
}

/* ---------------------------------------------------------------- closest point on a triangle (Ericson), as shares of its corners */
static real closest(const real *p, const real *a, const real *b, const real *c, real *s) {
  real ab[3], ac[3], ap[3], bp[3], cp[3], q[3];
  sub(b, a, ab), sub(c, a, ac), sub(p, a, ap);
  real d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) { s[0] = 1, s[1] = s[2] = 0; goto done; }
  sub(p, b, bp);
  real d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) { s[1] = 1, s[0] = s[2] = 0; goto done; }
  real vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) { real v = d1 / (d1 - d3); s[0] = 1 - v, s[1] = v, s[2] = 0; goto done; }
  sub(p, c, cp);
  real d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) { s[2] = 1, s[0] = s[1] = 0; goto done; }
  real vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) { real w = d2 / (d2 - d6); s[0] = 1 - w, s[1] = 0, s[2] = w; goto done; }
  real va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { real w = (d4 - d3) / (d4 - d3 + d5 - d6); s[0] = 0, s[1] = 1 - w, s[2] = w; goto done; }
  { real k = 1 / (va + vb + vc); s[1] = vb * k, s[2] = vc * k, s[0] = 1 - s[1] - s[2]; }
done:
  for (int k = 0; k < 3; k++) q[k] = p[k] - (s[0] * a[k] + s[1] * b[k] + s[2] * c[k]);
  return dot(q, q);
}

/* ---------------------------------------------------------------- a tree of boxes over triangles, for rays and nearest places */
typedef struct { real lo[3], hi[3]; int left, first, count; } Node;
typedef struct { Node *node; int *tri; int n; const real *V; const int *T; } Tree;

static void box(Tree *t, Node *b, int first, int count) {
  for (int k = 0; k < 3; k++) b->lo[k] = 1e30, b->hi[k] = -1e30;
  for (int i = first; i < first + count; i++) for (int c = 0; c < 3; c++) for (int k = 0; k < 3; k++) {
    real x = t->V[3 * t->T[3 * t->tri[i] + c] + k];
    b->lo[k] = MIN(b->lo[k], x), b->hi[k] = MAX(b->hi[k], x);
  }
}
static void split(Tree *t, int me) {
  Node *b = &t->node[me];
  if (b->count <= 4) return;
  int ax = 0;
  for (int k = 1; k < 3; k++) if (b->hi[k] - b->lo[k] > b->hi[ax] - b->lo[ax]) ax = k;
  real mid = 0;
  for (int i = b->first; i < b->first + b->count; i++) for (int c = 0; c < 3; c++) mid += t->V[3 * t->T[3 * t->tri[i] + c] + ax];
  mid /= 3 * b->count;
  int i = b->first, j = b->first + b->count - 1;
  while (i <= j) {
    const int *f = &t->T[3 * t->tri[i]];
    if ((t->V[3 * f[0] + ax] + t->V[3 * f[1] + ax] + t->V[3 * f[2] + ax]) / 3 < mid) i++;
    else { int s = t->tri[i]; t->tri[i] = t->tri[j], t->tri[j--] = s; }
  }
  int n = i - b->first;
  if (!n || n == b->count) n = b->count / 2;
  int L = t->n;
  t->n += 2;
  t->node[L] = (Node){.first = b->first, .count = n, .left = -1};
  t->node[L + 1] = (Node){.first = b->first + n, .count = b->count - n, .left = -1};
  b->left = L, b->count = 0;
  for (int k = 0; k < 2; k++) box(t, &t->node[L + k], t->node[L + k].first, t->node[L + k].count);
  split(t, L), split(t, L + 1);
}
static Tree plant(const real *V, int nt, const int *T) {
  Tree t = {malloc(sizeof(Node) * (2 * nt + 2)), malloc(sizeof(int) * (nt + 1)), 1, V, T};
  for (int i = 0; i < nt; i++) t.tri[i] = i;
  t.node[0] = (Node){.first = 0, .count = nt, .left = -1};
  box(&t, t.node, 0, nt);
  split(&t, 0);
  return t;
}
static void fell(Tree *t) { free(t->node), free(t->tri); }

static real far_box(const Node *b, const real *p) {
  real d = 0;
  for (int k = 0; k < 3; k++) { real e = MAX(MAX(b->lo[k] - p[k], p[k] - b->hi[k]), 0); d += e * e; }
  return d;
}
static real tree_near(const Tree *t, const real *p, real best, int *tri, real *share) {
  int stack[128], n = 0;
  *tri = -1;
  stack[n++] = 0;
  while (n) {
    const Node *b = &t->node[stack[--n]];
    if (far_box(b, p) >= best) continue;
    if (b->left < 0) {
      for (int i = b->first; i < b->first + b->count; i++) {
        const int *f = &t->T[3 * t->tri[i]];
        real s[3], d = closest(p, &t->V[3 * f[0]], &t->V[3 * f[1]], &t->V[3 * f[2]], s);
        if (d < best) best = d, *tri = t->tri[i], memcpy(share, s, sizeof s);
      }
    } else {
      int near = far_box(&t->node[b->left], p) < far_box(&t->node[b->left + 1], p) ? 0 : 1;
      stack[n++] = b->left + 1 - near, stack[n++] = b->left + near;
    }
  }
  return best;
}
/* want: 0 first hit, 1 last hit, 2 any hit. Returns the distance along d, or -1. */
static real tree_ray(const Tree *t, const real *o, const real *d, real tmax, int want, int *tri) {
  int stack[128], n = 0;
  real inv[3], best = want == 1 ? -1 : tmax;
  int hit = -1;
  for (int k = 0; k < 3; k++) inv[k] = 1 / (fabs(d[k]) < 1e-12 ? copysign(1e-12, d[k]) : d[k]);
  stack[n++] = 0;
  while (n) {
    const Node *b = &t->node[stack[--n]];
    real a = 1e-9, z = want == 1 ? tmax : best;
    for (int k = 0; k < 3; k++) {
      real u = (b->lo[k] - o[k]) * inv[k], v = (b->hi[k] - o[k]) * inv[k];
      a = MAX(a, MIN(u, v)), z = MIN(z, MAX(u, v));
    }
    if (a > z || (want == 1 && z < best)) continue;
    if (b->left >= 0) { stack[n++] = b->left, stack[n++] = b->left + 1; continue; }
    for (int i = b->first; i < b->first + b->count; i++) {
      const int *f = &t->T[3 * t->tri[i]];
      const real *A = &t->V[3 * f[0]];
      real e1[3], e2[3], h[3], s[3], q[3];
      sub(&t->V[3 * f[1]], A, e1), sub(&t->V[3 * f[2]], A, e2), cross(d, e2, h);
      real det = dot(e1, h);
      if (fabs(det) < 1e-14) continue;
      sub(o, A, s);
      real u = dot(s, h) / det;
      if (u < -1e-7 || u > 1 + 1e-7) continue;
      cross(s, e1, q);
      real v = dot(d, q) / det, r = dot(e2, q) / det;
      if (v < -1e-7 || u + v > 1 + 1e-7 || r < 1e-7 || r > tmax) continue;
      if (want == 1 ? r > best : r < best) best = r, hit = t->tri[i];
      if (want == 2 && hit >= 0) { *tri = hit; return best; }
    }
  }
  *tri = hit;
  return hit < 0 ? -1 : best;
}

void near_mesh(const real *V, int nt, const int *T, int n, const real *P, real reach, int *tri, real *share, real *dist) {
  Tree t = plant(V, nt, T);
  for (int i = 0; i < n; i++) dist[i] = sqrt(tree_near(&t, &P[3 * i], reach * reach, &tri[i], &share[3 * i]));
  fell(&t);
}
void rays(const real *V, int nt, const int *T, int n, const real *O, const real *D, real tmax, int want, real *out, int *tri) {
  Tree t = plant(V, nt, T);
  for (int i = 0; i < n; i++) out[i] = tree_ray(&t, &O[3 * i], &D[3 * i], tmax, want, &tri[i]);
  fell(&t);
}
/* Share of the sky each point sees: rays spread evenly over the half sphere of its normal, hits count less the further off they are. */
void daylight(const real *V, int nt, const int *T, int n, const real *P, const real *N, int count, real reach, real *out) {
  Tree t = plant(V, nt, T);
  for (int i = 0; i < n; i++) {
    const real *m = &N[3 * i];
    real a[3] = {fabs(m[0]) < .8, fabs(m[0]) >= .8, 0}, u[3], v[3], o[3], sum = 0;
    cross(a, m, u);
    real l = sqrt(dot(u, u));
    for (int k = 0; k < 3; k++) u[k] /= l, o[k] = P[3 * i + k] + m[k] * 1.5e-3;
    cross(m, u, v);
    for (int s = 0; s < count; s++) {
      real r = sqrt((s + .5) / count), f = 2.399963229728653 * s + 1.7 * i, c = sqrt(1 - r * r), d[3];
      for (int k = 0; k < 3; k++) d[k] = r * cos(f) * u[k] + r * sin(f) * v[k] + c * m[k];
      int tri;
      real h = tree_ray(&t, o, d, reach, 0, &tri);
      sum += h < 0 ? 1 : pow(h / reach, .7) * .85;
    }
    out[i] = sum / count;
  }
  fell(&t);
}

/* how much of the sky small discs (c: middles, n: their ways, area, own: how much of its light each one takes) hide from places */
void sky(int n, const real *P, const real *N, int m, const real *C, const real *W, const real *area, const real *own, real reach, real *out) {
  for (int i = 0; i < n; i++) {
    const real *p = &P[3 * i], *u = &N[3 * i];
    real sum = 0;
    for (int k = 0; k < m; k++) {
      real x = C[3 * k] - p[0], y = C[3 * k + 1] - p[1], z = C[3 * k + 2] - p[2], r2 = MAX(x * x + y * y + z * z, 1e-12);
      real a = u[0] * x + u[1] * y + u[2] * z, b = -(W[3 * k] * x + W[3 * k + 1] * y + W[3 * k + 2] * z);
      real v = a * b / r2 * area[k] * own[k] / (3.141592653589793 * r2 + area[k]);
      sum += a > 0 && b > 0 && r2 < reach * reach ? v : 0;
    }
    out[i] = MIN(MAX(sum, 0), 1);
  }
}

/* ---------------------------------------------------------------- distance field of a mesh: negative inside, only near the surface.
   solid: the inside is filled. Otherwise it is one layer of clothing; beyond its open edges (rim points) it only repels. */
void field(const real *V, const real *N, const unsigned char *rim, int nt, const int *T, const real *org, real h, const int *dim, real band, int solid, float *out) {
  i64 total = (i64)dim[0] * dim[1] * dim[2];
  Tree t = plant(V, nt, T);
  unsigned char *seen = calloc(total, 1);
  for (int f = 0; f < nt; f++) {
    int lo[3], hi[3];
    for (int k = 0; k < 3; k++) {
      real a = 1e30, b = -1e30;
      for (int c = 0; c < 3; c++) { real x = V[3 * T[3 * f + c] + k]; a = MIN(a, x), b = MAX(b, x); }
      lo[k] = MAX(0, (int)floor((a - band - org[k]) / h)), hi[k] = MIN(dim[k] - 1, (int)ceil((b + band - org[k]) / h));
    }
    for (int x = lo[0]; x <= hi[0]; x++) for (int y = lo[1]; y <= hi[1]; y++) for (int z = lo[2]; z <= hi[2]; z++) {
      i64 id = ((i64)x * dim[1] + y) * dim[2] + z;
      if (seen[id]) continue;
      seen[id] = 1;
      real p[3] = {org[0] + x * h, org[1] + y * h, org[2] + z * h}, s[3], q[3], m[3] = {0, 0, 0};
      int tri;
      real d = sqrt(tree_near(&t, p, band * band, &tri, s));
      if (tri < 0) { seen[id] = 2; continue; }
      const int *c = &T[3 * tri];
      for (int k = 0; k < 3; k++) {
        q[k] = p[k] - (s[0] * V[3 * c[0] + k] + s[1] * V[3 * c[1] + k] + s[2] * V[3 * c[2] + k]);
        m[k] = s[0] * N[3 * c[0] + k] + s[1] * N[3 * c[1] + k] + s[2] * N[3 * c[2] + k];
      }
      real side = dot(q, m);
      int edge = 0;
      if (rim) {
        int on = 1;
        for (int k = 0; k < 3; k++) if (s[k] > 1e-6 && !rim[c[k]]) on = 0;
        edge = on && fabs(side) < .75 * d;
      }
      out[id] = MIN(out[id], (float)(side < 0 && !edge ? -d : d));
    }
  }
  if (solid) {                                                   /* what cannot be reached from the corner is inside */
    int *stack = malloc(sizeof(int) * 3 * (total + 1));
    i64 n = 0;
    unsigned char *open = calloc(total, 1);
    stack[0] = stack[1] = stack[2] = 0, n = 1, open[0] = 1;
    while (n) {
      n--;
      int x = stack[3 * n], y = stack[3 * n + 1], z = stack[3 * n + 2];
      for (int k = 0; k < 6; k++) {
        int a = x + (k == 0) - (k == 1), b = y + (k == 2) - (k == 3), c = z + (k == 4) - (k == 5);
        if (a < 0 || b < 0 || c < 0 || a >= dim[0] || b >= dim[1] || c >= dim[2]) continue;
        i64 id = ((i64)a * dim[1] + b) * dim[2] + c;
        if (open[id] || seen[id] == 1) continue;
        open[id] = 1, stack[3 * n] = a, stack[3 * n + 1] = b, stack[3 * n + 2] = c, n++;
      }
    }
    for (i64 i = 0; i < total; i++) if (seen[i] != 1 && !open[i]) out[i] = (float)-band;
    free(stack), free(open);
  }
  free(seen), fell(&t);
}

static real probe(const float *S, const real *org, real h, const int *dim, const real *p, real *g) {
  real f[3];
  int i[3];
  for (int k = 0; k < 3; k++) {
    real u = (p[k] - org[k]) / h;
    u = MIN(MAX(u, 0), dim[k] - 1.001);
    i[k] = (int)u, f[k] = u - i[k];
  }
  real r = 0;
  g[0] = g[1] = g[2] = 0;
  for (int a = 0; a < 2; a++) for (int b = 0; b < 2; b++) for (int d = 0; d < 2; d++) {
    real v = S[((i64)(i[0] + a) * dim[1] + i[1] + b) * dim[2] + i[2] + d];
    real wa = a ? f[0] : 1 - f[0], wb = b ? f[1] : 1 - f[1], wd = d ? f[2] : 1 - f[2];
    r += wa * wb * wd * v;
    g[0] += (a ? 1 : -1) * wb * wd * v, g[1] += (b ? 1 : -1) * wa * wd * v, g[2] += (d ? 1 : -1) * wa * wb * v;
  }
  real l = sqrt(dot(g, g));
  if (l > 1e-9) g[0] /= l, g[1] /= l, g[2] /= l;
  return r;
}
void probe_all(const float *S, const real *org, real h, const int *dim, int n, const real *P, real *d, real *G) {
  for (int i = 0; i < n; i++) d[i] = probe(S, org, h, dim, &P[3 * i], &G[3 * i]);
}

/* ---------------------------------------------------------------- the cloth: position based dynamics in small steps
   x points, w how freely each moves (0 = pinned), E L threads and their lengths, pull / push their give when stretched / squeezed,
   B triples along a thread that want to stay straight, thick: distance kept from the body, apart: from the cloth itself. */
typedef struct { int n, ne, nb, steps, self_every; real gravity[3], dt, drag, thick, grip, apart, speed, h; } Setup;

void drape(const Setup *c, real *x, const real *w, const int *E, const real *L, const real *pull, const real *push, const int *B, const real *bend,
           const float *S, const real *org, const int *dim, const real *rest, const real *extra) {
  int n = c->n;
  real dt = c->dt, dt2 = dt * dt, *v = calloc(3 * n, sizeof(real)), *o = malloc(3 * n * sizeof(real));
  real cell = c->apart * 1.35;
  int size = 1 << 17, *head = malloc(size * sizeof(int)), *next = malloc(n * sizeof(int)), *pair = NULL, np = 0, cap = 0;
  for (int s = 0; s < c->steps; s++) {
    for (int i = 0; i < n; i++) {
      real *p = &x[3 * i], *q = &v[3 * i];
      memcpy(&o[3 * i], p, 3 * sizeof(real));
      if (w[i] <= 0) continue;
      real sp = 0;
      for (int k = 0; k < 3; k++) q[k] = (q[k] + c->gravity[k] * dt) * (1 - c->drag * dt), sp += q[k] * q[k];
      sp = sqrt(sp);
      real lim = sp > c->speed ? c->speed / sp : 1;
      for (int k = 0; k < 3; k++) p[k] += q[k] * lim * dt;
    }
    for (int j = 0; j < c->ne; j++) {
      int e = s & 1 ? c->ne - 1 - j : j;
      real *a = &x[3 * E[2 * e]], *b = &x[3 * E[2 * e + 1]], d[3], wa = w[E[2 * e]], wb = w[E[2 * e + 1]], sum = wa + wb;
      if (sum <= 0) continue;
      sub(b, a, d);
      real l = sqrt(dot(d, d)) + 1e-12, C = l - L[e], al = (C > 0 ? pull[e] : push[e]) / dt2, k = C / (sum + al) / l;
      for (int q = 0; q < 3; q++) a[q] += wa * k * d[q], b[q] -= wb * k * d[q];
    }
    for (int j = 0; j < c->nb; j++) {
      int e = s & 1 ? c->nb - 1 - j : j;
      const int *t = &B[3 * e];
      real *a = &x[3 * t[0]], *m = &x[3 * t[1]], *b = &x[3 * t[2]], sum = w[t[0]] + 4 * w[t[1]] + w[t[2]];
      if (sum <= 0) continue;
      real k = 1 / (sum + bend[e] / dt2);
      for (int q = 0; q < 3; q++) {
        real g = (a[q] - 2 * m[q] + b[q]) * k;
        a[q] -= w[t[0]] * g, m[q] += 2 * w[t[1]] * g, b[q] -= w[t[2]] * g;
      }
    }
    if (c->apart > 0) {
      if (s % c->self_every == 0) {                              /* who is close to whom, renewed now and then */
        np = 0;
        for (int i = 0; i < size; i++) head[i] = -1;
#define HASH(a, b, d) ((((unsigned)(a) * 73856093u) ^ ((unsigned)(b) * 19349663u) ^ ((unsigned)(d) * 83492791u)) & (size - 1))
        for (int i = 0; i < n; i++) {
          int q[3];
          for (int k = 0; k < 3; k++) q[k] = (int)floor(x[3 * i + k] / cell);
          unsigned id = HASH(q[0], q[1], q[2]);
          next[i] = head[id], head[id] = i;
        }
        for (int i = 0; i < n; i++) {
          int q[3];
          for (int k = 0; k < 3; k++) q[k] = (int)floor(x[3 * i + k] / cell);
          for (int a = -1; a < 2; a++) for (int b = -1; b < 2; b++) for (int d = -1; d < 2; d++)
            for (int j = head[HASH(q[0] + a, q[1] + b, q[2] + d)]; j >= 0; j = next[j]) {
              if (j <= i) continue;
              real e[3];
              sub(&x[3 * i], &x[3 * j], e);
              if (dot(e, e) > cell * cell) continue;
              sub(&rest[3 * i], &rest[3 * j], e);                /* neighbours in the cut do not push each other */
              if (dot(e, e) < 2.2 * cell * cell) continue;
              if (np == cap) cap = cap ? 2 * cap : 65536, pair = realloc(pair, 2 * cap * sizeof(int));
              pair[2 * np] = i, pair[2 * np + 1] = j, np++;
            }
        }
      }
      for (int j = 0; j < np; j++) {
        int a = pair[2 * j], b = pair[2 * j + 1];
        real d[3], sum = w[a] + w[b];
        sub(&x[3 * b], &x[3 * a], d);
        real l2 = dot(d, d);
        if (sum <= 0 || l2 >= c->apart * c->apart || l2 < 1e-16) continue;
        real l = sqrt(l2), k = (l - c->apart) / sum / l;
        for (int q = 0; q < 3; q++) {
          real r = .15 * ((x[3 * a + q] - o[3 * a + q]) - (x[3 * b + q] - o[3 * b + q]));
          x[3 * a + q] += w[a] * (k * d[q] - r / sum), x[3 * b + q] -= w[b] * (k * d[q] - r / sum);
        }
      }
    }
    for (int i = 0; i < n; i++) {
      if (w[i] <= 0) continue;
      real *p = &x[3 * i], g[3], thick = c->thick + (extra ? extra[i] : 0), d = probe(S, org, c->h, dim, p, g) - thick;
      if (d < 0) {
        real push_out = MIN(-d, .004), m[3], along = 0;
        for (int k = 0; k < 3; k++) p[k] += push_out * g[k];
        for (int k = 0; k < 3; k++) m[k] = p[k] - o[3 * i + k], along += m[k] * g[k];
        real t2 = 0;
        for (int k = 0; k < 3; k++) m[k] -= along * g[k], t2 += m[k] * m[k];
        real t = sqrt(t2), hold = t > 1e-12 ? MIN(1, c->grip * push_out / t + .02) : 0;
        for (int k = 0; k < 3; k++) p[k] -= hold * m[k];
      }
    }
    for (int i = 0; i < 3 * n; i++) v[i] = (x[i] - o[i]) / dt;
  }
  free(v), free(o), free(head), free(next), free(pair);
}

/* ---------------------------------------------------------------- thinning out: joins neighbouring points where it changes the shape least.
   line[v]: -1 inside a panel, else a bit mask of the seams and edges the point lies on; such points only move along them.
   care[v]: how much its surroundings matter. tag: any number per triangle, kept with it. Every kept point is one of the old ones:
   map[v] says which. */
typedef struct { real cost; int a, b, stamp; } Move;
typedef struct { real q[10]; } Quadric;

static void plane_add(Quadric *Q, const real *n, real d, real k) {
  real p[4] = {n[0], n[1], n[2], d};
  for (int i = 0, m = 0; i < 4; i++) for (int j = i; j < 4; j++) Q->q[m++] += k * p[i] * p[j];
}
static real error_at(const Quadric *A, const Quadric *B, const real *p) {
  real q[10];
  for (int i = 0; i < 10; i++) q[i] = A->q[i] + B->q[i];
  return q[0] * p[0] * p[0] + 2 * q[1] * p[0] * p[1] + 2 * q[2] * p[0] * p[2] + 2 * q[3] * p[0] + q[4] * p[1] * p[1] + 2 * q[5] * p[1] * p[2] +
         2 * q[6] * p[1] + q[7] * p[2] * p[2] + 2 * q[8] * p[2] + q[9];
}
static void heap_push(Move **h, int *n, int *cap, Move m) {
  if (*n == *cap) *cap = *cap ? 2 * *cap : 4096, *h = realloc(*h, *cap * sizeof(Move));
  int i = (*n)++;
  while (i && (*h)[(i - 1) / 2].cost > m.cost) (*h)[i] = (*h)[(i - 1) / 2], i = (i - 1) / 2;
  (*h)[i] = m;
}
static Move heap_pop(Move *h, int *n) {
  Move top = h[0], m = h[--*n];
  int i = 0;
  for (;;) {
    int c = 2 * i + 1;
    if (c >= *n) break;
    if (c + 1 < *n && h[c + 1].cost < h[c].cost) c++;
    if (h[c].cost >= m.cost) break;
    h[i] = h[c], i = c;
  }
  h[i] = m;
  return top;
}
typedef struct { int *f, n, cap; } Fan;
static void fan_add(Fan *f, int t) {
  if (f->n == f->cap) f->cap = f->cap ? 2 * f->cap : 8, f->f = realloc(f->f, f->cap * sizeof(int));
  f->f[f->n++] = t;
}
static int holds(const int *f, int v) { return f[0] == v || f[1] == v || f[2] == v; }

int thin_out(int nv, const real *V, int nt, int *T, int *tag, const int *line, const real *care, int goal, real longest, int *map) {
  Quadric *Q = calloc(nv, sizeof(Quadric));
  Fan *fan = calloc(nv, sizeof(Fan));
  int *stamp = calloc(nv, sizeof(int)), *alive = malloc(nt * sizeof(int)), left = nt, n = 0, cap = 0;
  Move *heap = NULL;
  for (int i = 0; i < nv; i++) map[i] = i;
  for (int t = 0; t < nt; t++) {
    const int *f = &T[3 * t];
    real a[3], b[3], m[3];
    sub(&V[3 * f[1]], &V[3 * f[0]], a), sub(&V[3 * f[2]], &V[3 * f[0]], b), cross(a, b, m);
    real l = sqrt(dot(m, m));
    alive[t] = l > 1e-14;
    if (!alive[t]) { left--; continue; }
    for (int c = 0; c < 3; c++) fan_add(&fan[f[c]], t);
    for (int k = 0; k < 3; k++) m[k] /= l;
    for (int c = 0; c < 3; c++) plane_add(&Q[f[c]], m, -dot(m, &V[3 * f[0]]), l / 6 * care[f[c]]);
    for (int c = 0; c < 3; c++) {                                /* seams and edges keep their course: a wall stands on them */
      int p = f[c], q = f[(c + 1) % 3];
      if (line[p] < 0 || line[q] < 0 || !(line[p] & line[q])) continue;
      real e[3], g[3];
      sub(&V[3 * q], &V[3 * p], e), cross(e, m, g);
      real k = sqrt(dot(g, g)) + 1e-12;
      for (int z = 0; z < 3; z++) g[z] /= k;
      plane_add(&Q[p], g, -dot(g, &V[3 * p]), k * k * 2), plane_add(&Q[q], g, -dot(g, &V[3 * p]), k * k * 2);
    }
  }
#define OFFER(a, b) do { \
    int A = (a), B = (b); \
    if (line[A] < 0 || (line[B] >= 0 && (line[A] & line[B]) == line[A])) { \
      real d[3]; \
      sub(&V[3 * A], &V[3 * B], d); \
      if (dot(d, d) < longest * longest) \
        heap_push(&heap, &n, &cap, (Move){error_at(&Q[A], &Q[B], &V[3 * B]) + 1e-9 * dot(d, d) * (care[A] + care[B]), A, B, stamp[A] + stamp[B]}); \
    } \
  } while (0)
  for (int t = 0; t < nt; t++) if (alive[t]) for (int c = 0; c < 3; c++) { OFFER(T[3 * t + c], T[3 * t + (c + 1) % 3]); OFFER(T[3 * t + (c + 1) % 3], T[3 * t + c]); }
  while (left > goal && n) {
    Move m = heap_pop(heap, &n);
    int a = m.a, b = m.b;
    if (map[a] != a || map[b] != b || m.stamp != stamp[a] + stamp[b]) continue;
    int shared = 0, common = 0, third = 0, bad = 0;
    int ring[256], uses[256], nr = 0;                            /* the neighbours of a */
    for (int i = 0; i < fan[a].n && !bad; i++) {
      int *f = &T[3 * fan[a].f[i]];
      for (int c = 0; c < 3; c++) if (f[c] != a) {
        int k = 0;
        while (k < nr && ring[k] != f[c]) k++;
        if (k == nr) { if (nr == 256) { bad = 1; break; } ring[nr] = f[c], uses[nr++] = 0; }
        uses[k]++;
      }
      if (holds(f, b)) { shared++; for (int c = 0; c < 3; c++) third += f[c] != a && f[c] != b; continue; }
      real p[3][3], e[3], g[3], n0[3], n1[3], cd[3];
      for (int c = 0; c < 3; c++) memcpy(p[c], &V[3 * f[c]], sizeof p[c]);
      sub(p[1], p[0], e), sub(p[2], p[0], g), cross(e, g, n0);
      for (int c = 0; c < 3; c++) if (f[c] == a) memcpy(p[c], &V[3 * b], sizeof p[c]);
      sub(p[1], p[0], e), sub(p[2], p[0], g), cross(e, g, n1), sub(p[2], p[1], cd);
      real l0 = sqrt(dot(n0, n0)), l1 = sqrt(dot(n1, n1)), long2 = MAX(MAX(dot(e, e), dot(g, g)), dot(cd, cd));
      if (dot(n0, n1) < .35 * l0 * l1 || l1 < .04 * long2 || long2 > 1.7 * longest * longest) bad = 1;
    }
    if (bad || !shared || shared > 2) continue;
    for (int k = 0; k < nr; k++) if (ring[k] != b) {             /* points next to both must belong to a face of both */
      for (int j = 0; j < fan[b].n; j++) if (holds(&T[3 * fan[b].f[j]], ring[k])) { common++; break; }
    }
    if (common != third) continue;
    for (int i = 0; i < 10; i++) Q[b].q[i] += Q[a].q[i];
    map[a] = b;
    for (int i = 0; i < fan[a].n; i++) {
      int t = fan[a].f[i], *f = &T[3 * t];
      if (holds(f, b)) {
        alive[t] = 0, left--;
        for (int c = 0; c < 3; c++) if (f[c] != a) {
          Fan *g = &fan[f[c]];
          for (int j = 0; j < g->n; j++) if (g->f[j] == t) { g->f[j] = g->f[--g->n]; break; }
        }
      } else {
        for (int c = 0; c < 3; c++) if (f[c] == a) f[c] = b;
        fan_add(&fan[b], t);
      }
    }
    fan[a].n = 0, stamp[b]++;
    for (int i = 0; i < fan[b].n; i++) { int *f = &T[3 * fan[b].f[i]]; for (int c = 0; c < 3; c++) if (f[c] != b) { OFFER(f[c], b); OFFER(b, f[c]); } }
  }
  int k = 0;
  for (int t = 0; t < nt; t++) if (alive[t]) memmove(&T[3 * k], &T[3 * t], 3 * sizeof(int)), tag[k++] = tag[t];
  for (int i = 0; i < nv; i++) { int r = i; while (map[r] != r) r = map[r]; map[i] = r; }
  for (int i = 0; i < nv; i++) free(fan[i].f);
  free(Q), free(fan), free(stamp), free(alive), free(heap);
  return k;
}
