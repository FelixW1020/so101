"""Ways to damage the future frame, each at five severities (level 0 = the clean frame).

Every function takes and returns uint8 images (H, W, 3) at the frame cache's size (320 x 240,
half the camera's 640 x 480). Pixel sizes below are at that size, which is close to the 224 px the
encoders read, so "blur sigma 4" means about 4 px of blur as the encoder sees it.

    family         imitates                         knob (levels 1..5)            should actions change?
    blur           soft generated frames            Gaussian sigma 1..8 px        no
    lowres         a video model with fewer pixels  downsample x2..x8, upsample   no
    jpeg           codec artefacts                  quality 50..5                 no
    noise          sampling noise                   sigma 0.02..0.2               no
    arm_smear      smear on the moving arm only     sigma 2..12 where frames differ   no
    color          tone drifting between frames     gain and gamma 5%..40%        no
    block_moved    a hallucinated object position   shift the block 5..40 px      no (the arm's motion sets them)
    block_missing  a vanished object                inpaint the block, 20%..100%  no
    wrong_moment   a different future               frame 0.2..1.0 s off          YES: error must rise
    predicted      a learned predictor's output     blend real -> predicted 20%..100%   no

Masks are cheap because the camera never moves: the arm is where the two frames differ, and the
block is where an episode's first frame (block at its start) differs from its last (block in the
bin) and the colourful stickers disappear. The last frame also gives the empty table to paint over
the block. The block families only touch frames where the block still sits at its start.

    $PY corruptions.py      # writes results/idm_robustness/corruptions.jpg: every family at every level
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

LEVELS: dict[str, list[float]] = {
    "blur": [1, 2, 4, 6, 8],
    "lowres": [2, 3, 4, 6, 8],
    "jpeg": [50, 30, 20, 10, 5],
    "noise": [0.02, 0.05, 0.1, 0.15, 0.2],
    "arm_smear": [2, 4, 6, 9, 12],
    "color": [0.05, 0.1, 0.2, 0.3, 0.4],
    "block_moved": [5, 10, 20, 30, 40],
    "block_missing": [0.2, 0.4, 0.6, 0.8, 1.0],
    "wrong_moment": [0.2, 0.4, 0.6, 0.8, 1.0],
    "predicted": [0.2, 0.4, 0.6, 0.8, 1.0],
    "video_model": [0.2, 0.4, 0.6, 0.8, 1.0],
}
SYNTHETIC = ["blur", "lowres", "jpeg", "noise"]  # training arm B draws from these
BLOCK_FAMILIES = ("block_moved", "block_missing")  # only change frames where the block is still at its start
FPS = 30


def blur(img, sigma):
    return cv2.GaussianBlur(img, (0, 0), sigma)


def lowres(img, factor):
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, round(w / factor)), max(1, round(h / factor))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def jpeg(img, quality):
    ok, buf = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy()


def noise(img, sigma, rng):
    x = img.astype(np.float32) / 255 + rng.normal(0, sigma, img.shape).astype(np.float32)
    return (np.clip(x, 0, 1) * 255).round().astype(np.uint8)


def moving_mask(fut, now, grow: int = 7):
    """Soft mask (H, W) in [0, 1] of where the two frames differ: the arm, in both positions."""
    d = np.abs(fut.astype(np.int16) - now.astype(np.int16)).max(-1)
    m = (d > 25).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.dilate(m, np.ones((grow, grow), np.uint8))
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3)


def arm_smear(fut, now, sigma):
    m = moving_mask(fut, now)[..., None]
    return (m * blur(fut, sigma) + (1 - m) * fut).round().astype(np.uint8)


def color(img, strength, rng):
    """Per-channel gain and an overall gamma change, each off by `strength` in a random direction."""
    gain = 1 + strength * rng.choice([-1, 1], 3) * rng.uniform(0.5, 1, 3)
    gamma = 1 + strength * rng.choice([-1, 1])
    x = np.clip(img.astype(np.float32) / 255 * gain, 0, 1) ** gamma
    return (x * 255).round().astype(np.uint8)


# ---- the block ----------------------------------------------------------------------------------

def block_info(first: np.ndarray, last: np.ndarray) -> dict | None:
    """The block at its starting spot in one episode. Where the first frame (block at its start) and
    the last (block in the bin) differ there are a few blobs: the block's start, the block in the
    bin, and bits of arm and cable. The cube's stickers are the only saturated colours on the table,
    so its start is the blob that is colourful in the first frame and plain in the last. Returns the
    mask, the block's pixels and the empty table under it, or None if no blob is clearly the block."""
    d = np.abs(first.astype(np.int16) - last.astype(np.int16)).max(-1)
    m = cv2.morphologyEx((d > 30).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    sat_f = cv2.cvtColor(first, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32)
    sat_l = cv2.cvtColor(last, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32)
    best, best_score = None, 25.0  # mean saturation must drop by at least this much
    for i in range(1, n):
        if not 60 <= stats[i, cv2.CC_STAT_AREA] <= 2500:
            continue
        sel = lab == i
        score = float(sat_f[sel].mean() - sat_l[sel].mean())
        if score > best_score:
            best, best_score = i, score
    if best is None:
        return None
    # Cover the whole cube: its white faces are too close to the wood to threshold, so take the
    # changed pixels near the colourful blob, and fill their bounding box with some margin. Painting
    # a little extra empty table is harmless.
    x, y, w, h = stats[best, :4]
    near = np.zeros(d.shape, bool)
    near[max(0, y - 14):y + h + 14, max(0, x - 14):x + w + 14] = True
    bx, by, bw, bh = cv2.boundingRect(((d > 18) & near).astype(np.uint8))
    mask = np.zeros(d.shape, np.uint8)
    mask[max(0, by - 9):by + bh + 9, max(0, bx - 9):bx + bw + 9] = 1
    bx, by, bw, bh = cv2.boundingRect(mask)
    return {"mask": mask.astype(bool), "box": (bx, by, bw, bh), "block": first.copy(), "table": last.copy()}


def block_present(fut: np.ndarray, info: dict | None) -> bool:
    """Is the block still sitting on its mark, unoccluded, in this frame?"""
    if info is None:
        return False
    m = info["mask"]
    return float(np.abs(fut[m].astype(np.int16) - info["block"][m].astype(np.int16)).mean()) < 15


def _soft(mask: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.5)[..., None]


def block_missing(fut, info, opacity):
    m = _soft(info["mask"]) * opacity
    return (m * info["table"] + (1 - m) * fut).round().astype(np.uint8)


def block_moved(fut, info, shift, rng):
    """Paint the block out, then paint it back `shift` px away in a random direction (staying in frame)."""
    out = block_missing(fut, info, 1.0).astype(np.float32)
    h, w = fut.shape[:2]
    bx, by, bw, bh = info["box"]
    a = rng.uniform(0, 2 * np.pi)
    dx, dy = int(round(shift * np.cos(a))), int(round(shift * np.sin(a)))
    dx = int(np.clip(dx, -bx, w - bx - bw))
    dy = int(np.clip(dy, -by, h - by - bh))
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    moved_px = cv2.warpAffine(fut, M, (w, h))
    moved_m = cv2.warpAffine(_soft(info["mask"])[..., 0], M, (w, h))[..., None]
    return (moved_m * moved_px + (1 - moved_m) * out).round().astype(np.uint8)


# ---- one entry point ----------------------------------------------------------------------------

def corrupt(family: str, level: int, fut: np.ndarray, now: np.ndarray, rng: np.random.Generator,
            ctx: dict | None = None) -> np.ndarray:
    """The future frame `fut` damaged by `family` at `level` (0 = clean, 1..5 = the LEVELS values).

    ctx carries what some families need: "block" (block_info of the episode) for the block families,
    "frame_at" (offset in frames from the true future -> frame) for wrong_moment, "pred" (the
    predictor's frame) for predicted. Families that can't apply to a sample return it unchanged."""
    if level == 0:
        return fut
    v = LEVELS[family][level - 1]
    ctx = ctx or {}
    if family == "blur":
        return blur(fut, v)
    if family == "lowres":
        return lowres(fut, v)
    if family == "jpeg":
        return jpeg(fut, v)
    if family == "noise":
        return noise(fut, v, rng)
    if family == "arm_smear":
        return arm_smear(fut, now, v)
    if family == "color":
        return color(fut, v, rng)
    if family in BLOCK_FAMILIES:
        info = ctx.get("block")
        if not block_present(fut, info):
            return fut
        return block_missing(fut, info, v) if family == "block_missing" else block_moved(fut, info, v, rng)
    if family == "wrong_moment":
        return ctx["frame_at"](round(v * FPS))
    if family in ("predicted", "video_model"):
        return ((1 - v) * fut.astype(np.float32) + v * ctx["pred"].astype(np.float32)).round().astype(np.uint8)
    raise ValueError(f"unknown corruption {family!r}")


def random_synthetic(fut: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Training arm B: one of blur / low-res / JPEG / noise at a random level."""
    return corrupt(rng.choice(SYNTHETIC), int(rng.integers(1, 6)), fut, fut, rng)


def contact_sheet(out: Path) -> None:
    """Every family at every level on one real sample from the demos (for the README)."""
    from common import EpisodeFrames, demo_cache

    ep = EpisodeFrames(demo_cache(), episode=3)
    t = 60  # the arm on its way to the block, block still on its mark
    now, fut = ep.frame(t), ep.frame(t + 15)
    ctx = ep.context(t + 15, pred=None)
    rows = []
    for fam in LEVELS:
        if fam in ("predicted", "video_model"):
            continue
        tiles = [fut] + [corrupt(fam, lv, fut, now, np.random.default_rng(lv), ctx) for lv in range(1, 6)]
        row = np.concatenate([cv2.resize(x, (160, 213)) for x in tiles], 1)
        label = np.full((213, 130, 3), 255, np.uint8)
        cv2.putText(label, fam, (4, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(np.concatenate([label, row], 1))
    head = np.full((28, rows[0].shape[1], 3), 255, np.uint8)
    for i, txt in enumerate(["clean"] + [f"level {k}" for k in range(1, 6)]):
        cv2.putText(head, txt, (130 + 160 * i + 40, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    sheet = np.concatenate([head] + rows, 0)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"wrote {out}")


if __name__ == "__main__":
    contact_sheet(Path(__file__).resolve().parents[2] / "results" / "idm_robustness" / "corruptions.jpg")
