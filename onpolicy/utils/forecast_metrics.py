"""Closed-loop scoring of the OGM forecasts against ground-truth occupancy.

A forecast made at step t for step t + l is compared with the occupancy at step t + l, moved into
the robot's frame at step t. Three ground truths are scored side by side (column `gt`):

  0 sim          the simulator's semantic map that starts every Unity observation (0 free,
                 1 pedestrian, 2 obstacle, 3 robot, 4 outside the arena): full footprints, no
                 occlusion. Cells outside the arena are left out; the ego robot's own footprint is
                 removed (the LiDAR never sees it); everything else that is not free is occupied.
  1 lidar_ego    the robot's own LiDAR occupancy map at t + l (what the forecaster is trained on)
  2 lidar_union  the LiDAR maps of all robots at t + l, merged in the ego frame

Frames (measured on the released builds):
  * the forecast grid is the LiDAR grid of onpolicy.utils.ogm_util.transform_lidar_to_ogm;
  * the semantic map is its anti-transpose, one cell off (the LiDAR rasteriser rounds towards zero);
  * grid rows follow the world z axis and columns the world x axis (0.1 m per cell): a map taken at
    a position (dx, dz) away lines up with the ego's map after a shift of (+dz, +dx) cells.
Cells that the moved map does not cover are left out.

Per scored map the scorer keeps the sufficient statistics of the paper's metrics, so that pooled
values can be computed afterwards with any weighting (cosim/colab/aggregate_matrix.py):
  ssim                 global SSIM of Eq. 4 (constants for data range 1) over the scored cells
  se_occ, se_free      squared error in occupied / free GT cells, and their counts n_occ, n_free
                       (WMSE of Eq. 5 with median-frequency-balanced class weights)
  inter, union         IoU of the forecast thresholded at 0.5 with the GT occupied cells
"""
import numpy as np

SEM_FREE, SEM_PED, SEM_OBST, SEM_ROBOT, SEM_OUT = 0, 1, 2, 3, 4
GT_SIM, GT_LIDAR_EGO, GT_LIDAR_UNION = 0, 1, 2
C1, C2 = 0.01 ** 2, 0.03 ** 2
EGO_RADIUS_CELLS = 4


def _shift(a, dr, dc):
    """a[..., r, c] -> out[..., r + dr, c + dc]; returns (out, covered mask)."""
    h, w = a.shape[-2:]
    out = np.zeros_like(a)
    cov = np.zeros((h, w), dtype=bool)
    if abs(dr) < h and abs(dc) < w:
        rs, rd = (slice(0, h - dr), slice(dr, h)) if dr >= 0 else (slice(-dr, h), slice(0, h + dr))
        cs, cd = (slice(0, w - dc), slice(dc, w)) if dc >= 0 else (slice(-dc, w), slice(0, w + dc))
        out[..., rd, cd] = a[..., rs, cs]
        cov[rd, cd] = True
    return out, cov


def sim_occupancy(sem):
    """(..., 64, 64) semantic maps as sent by Unity -> (occupied, scored) masks in the forecast grid."""
    g = np.rot90(sem, 3, axes=(-2, -1))[..., ::-1]
    h, w = g.shape[-2:]
    yy, xx = np.ogrid[:h, :w]
    ego = (yy - h // 2) ** 2 + (xx - w // 2) ** 2 <= EGO_RADIUS_CELLS ** 2
    occ, cov = _shift((g != SEM_FREE) & (g != SEM_OUT) & ~((g == SEM_ROBOT) & ego), -1, -1)
    inside, _ = _shift(g != SEM_OUT, -1, -1)
    return occ, cov & inside


def score(pred, occ, cov):
    """One forecast (H, W) in [0, 1] against one GT occupied mask over the scored cells."""
    p = pred[cov].astype(np.float64)
    g = occ[cov].astype(np.float64)
    if p.size == 0:
        return None
    mp, mg = p.mean(), g.mean()
    vp, vg = p.var(), g.var()
    cpg = ((p - mp) * (g - mg)).mean()
    ssim = ((2 * mp * mg + C1) * (2 * cpg + C2)) / ((mp ** 2 + mg ** 2 + C1) * (vp + vg + C2))
    err = (p - g) ** 2
    o = g > 0.5
    po = p > 0.5
    return (ssim, err[o].sum(), err[~o].sum(), o.sum(), (~o).sum(), (po & o).sum(), (po | o).sum())


FIELDS = ['step', 'thread', 'robot', 'horizon', 'gt', 'ssim', 'se_occ', 'se_free', 'n_occ', 'n_free',
          'inter', 'union']


class ForecastScorer:
    """Keeps the last H forecasts of every robot and scores them when their target step arrives.

    update() is called once per environment step, after the forecasts of that step were made:
      sem   (B, N, 64, 64)       semantic maps of the step's observation
      pos   (B, N, 2)            robot (x, z) of the step
      pred  (B, N, H+1, 64, 64)  forecasts made at the step; index 0 is the robot's current LiDAR map
      dones (B, N)               robots whose episode ended at the step (their observation is the
                                 terminal one; forecasts pending for them are dropped afterwards)
    """

    def __init__(self, n_threads, n_agents, resolution=0.1):
        self.B, self.N, self.res = n_threads, n_agents, resolution
        self.hist = []            # (step, pos, pred, valid) of the last H steps
        self.rows = []
        self.step = 0

    def _cells(self, d):
        return int(round(d[1] / self.res)), int(round(d[0] / self.res))

    def update(self, sem, pos, pred, dones=None):
        H = pred.shape[2] - 1
        sim_occ, sim_cov = sim_occupancy(sem)
        lidar = pred[:, :, 0] > 0.5
        dones = np.zeros((self.B, self.N), bool) if dones is None else np.asarray(dones, bool).reshape(self.B, self.N)
        for (s, p0, pr, valid) in self.hist + [(self.step, pos, pred, np.ones((self.B, self.N), bool))]:
            l = self.step - s
            if l < 0 or l > H:
                continue
            for b in range(self.B):
                for a in range(self.N):
                    if not valid[b, a]:
                        continue
                    f = pr[b, a, l]
                    dr, dc = self._cells(pos[b, a] - p0[b, a])
                    o, c = _shift(sim_occ[b, a], dr, dc)
                    _, c2 = _shift(sim_cov[b, a], dr, dc)
                    cands = [(GT_SIM, o, c & c2)]
                    o, c = _shift(lidar[b, a], dr, dc)
                    cands.append((GT_LIDAR_EGO, o, c))
                    u = o.copy()
                    for j in range(self.N):
                        if j != a:
                            u |= _shift(lidar[b, j], *self._cells(pos[b, j] - p0[b, a]))[0]
                    cands.append((GT_LIDAR_UNION, u, c))
                    for gt, occ, cov in cands:
                        r = score(f, occ, cov)
                        if r is not None:
                            self.rows.append((s, b, a, l, gt) + tuple(r))
        # a forecast made at a terminal step, or pending for a robot whose episode ended, is dropped
        for (_, _, _, valid) in self.hist:
            valid &= ~dones
        self.hist.append((self.step, pos.copy(), pred.astype(np.float32), ~dones))
        self.hist = [h for h in self.hist if self.step + 1 - h[0] <= H]
        self.step += 1

    def save(self, path):
        a = np.array(self.rows, dtype=np.float64).reshape(-1, len(FIELDS))
        np.savez_compressed(path, **{f: a[:, i] for i, f in enumerate(FIELDS)})
        return a.shape[0]
