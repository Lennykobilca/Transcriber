"""Who said what: speaker labels for a transcript.

Uses the word timings from the speech model plus the speaker-embedding network that voice matching already ships (WeSpeaker, ONNX):
speech is cut into short parts (about 1-2.5 s) at the places where words are, every part gets a voiceprint, similar voiceprints are
grouped into speakers (average-linkage clustering on cosine distance), and every word takes the speaker of its part.  Runs after the
recording, on the CPU, in a few minutes for an hour of conversation.  No new download."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable

import numpy as np

RATE = 16000
GAP = 0.5                  # a pause longer than this between words starts a new span of speech
PART_MAX = 2.5             # spans are cut into parts of at most this many seconds
PART_MIN = 1.0             # shorter parts are widened (a one-word "yeah" has too little voice to measure)
DISTANCE = 0.62            # cosine distance below which two voiceprints are treated as the same voice (average linkage)
NEURAL_FOLD = 0.04         # (neural method) a voice with less than this share of all the speech is not counted as a speaker (it joins the nearest one)
NEURAL_DISTANCE = 0.70     # same idea for the neural method's windows: below this cosine distance (average linkage) two stretches are one voice
TURN_BREAK = 45.0          # a single speaker's long monologue is split into paragraphs after this many seconds (at a sentence end)


def stamp(sec: float) -> str:
    sec = int(max(0, sec))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def build_parts(words: list[tuple[float, str]]) -> tuple[list[tuple[float, float]], list[int]]:
    """Cut the speech into parts.  Returns ([(start, end)], part index of every word)."""
    n = len(words)
    ends = [min(words[i + 1][0], words[i][0] + 0.6) if i + 1 < n else words[i][0] + 0.4 for i in range(n)]      # (a word lasts about half a second)
    spans, cur = [], [0]
    for i in range(1, n):
        if words[i][0] - ends[i - 1] > GAP:
            spans.append(cur); cur = []
        cur.append(i)
    if n:
        spans.append(cur)
    parts: list[tuple[float, float]] = []
    word_part = [0] * n
    for idx in spans:
        t0, t1 = words[idx[0]][0], ends[idx[-1]]
        k = max(1, math.ceil((t1 - t0) / PART_MAX))
        edges = [t0 + (t1 - t0) * j / k for j in range(k + 1)]
        base = len(parts)
        for j in range(k):
            parts.append((edges[j], edges[j + 1]))
        for i in idx:
            j = min(k - 1, int(np.searchsorted(edges, words[i][0], side="right")) - 1)
            word_part[i] = base + max(0, j)
    return parts, word_part


def _merge_into(vecs: np.ndarray, lab: np.ndarray, i: int, targets: list | None = None) -> None:
    """Relabel cluster i as the cluster (among `targets`, default all others) whose centre is closest to it."""
    ids = [j for j in (targets if targets is not None else np.unique(lab)) if j != i]
    c = vecs[lab == i].mean(axis=0)
    cents = {j: vecs[lab == j].mean(axis=0) for j in ids}
    j = max(cents, key=lambda s: float(cents[s] @ c) / (np.linalg.norm(cents[s]) * np.linalg.norm(c) + 1e-9))
    lab[lab == i] = j


def _split_widest(vecs: np.ndarray, weights: np.ndarray, lab: np.ndarray) -> None:
    """Split the most spread-out cluster in two (2-means) - used when you say there were more speakers than were found."""
    from scipy.cluster.vq import kmeans2
    X = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)
    best, spread = None, -1.0
    for i in np.unique(lab):
        sel = lab == i
        if sel.sum() < 4:
            continue
        sp = float(((X[sel] - X[sel].mean(axis=0)) ** 2).sum())
        if sp > spread:
            best, spread = i, sp
    if best is None:
        return
    idx = np.flatnonzero(lab == best)
    _c, half = kmeans2(X[idx], 2, minit="++", seed=0)
    lab[idx[half == 1]] = lab.max() + 1


def cluster(vecs: np.ndarray, weights: np.ndarray, n_speakers: int = 0, distance: float = DISTANCE, fold: float = 0.04) -> np.ndarray:
    """Group voiceprints into speakers.  Average-linkage clustering cut at `distance`; then any "speaker" with under `fold` of the speech
    (or under 3 stretches) is noise - a cough, cross-talk, a distant voice - and is folded into the closest real one.  n_speakers > 0 =
    you know how many people spoke: the smallest clusters are absorbed until that many are left (or the most spread-out one is split if
    there were too few).  Returns a label per vector (0, 1, 2 ...)."""
    m = len(vecs)
    if m < 2:
        return np.zeros(m, dtype=int)
    from scipy.cluster.hierarchy import fcluster, linkage
    lab = fcluster(linkage(vecs, method="average", metric="cosine"), distance, criterion="distance") - 1
    tot = weights.sum()
    while len(np.unique(lab)) > 1:
        ids = list(np.unique(lab))
        share = {i: weights[lab == i].sum() / tot for i in ids}
        small = [i for i in ids if share[i] < fold or (lab == i).sum() < 3]
        real = [i for i in ids if i not in small]
        if not small or not real:
            break
        _merge_into(vecs, lab, min(small, key=lambda s: share[s]), real)
    if n_speakers > 0:
        while len(np.unique(lab)) > n_speakers:
            ids = list(np.unique(lab))
            _merge_into(vecs, lab, min(ids, key=lambda s: weights[lab == s].sum()))
        guard = 0
        while len(np.unique(lab)) < n_speakers and guard < 10:
            before = len(np.unique(lab)); _split_widest(vecs, weights, lab); guard += 1
            if len(np.unique(lab)) == before:
                break
    return np.unique(lab, return_inverse=True)[1]


def spectral_cluster(vecs: np.ndarray, n_speakers: int = 0, max_speakers: int = 8, prune: float = 0.12, fold: float = 0.03,
                     weights: np.ndarray | None = None) -> np.ndarray:
    """Spectral clustering of voiceprints.  Builds a cosine-similarity graph (each voiceprint keeps its closest ~12 % as neighbours),
    reads the number of speakers from the biggest gap in the Laplacian's eigenvalues (or uses n_speakers when given), and k-means in the
    eigenvector space.  Much less thrown off by odd stretches (laughter, cross-talk) than hierarchical clustering."""
    X = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)
    m = len(X)
    if m < 3:
        return np.zeros(m, dtype=int)
    A = np.clip(X @ X.T, 0, None)
    np.fill_diagonal(A, 0)
    p = max(3, int(math.ceil(prune * m)))
    keep = np.argsort(-A, axis=1)[:, :p]
    P = np.zeros_like(A)
    np.put_along_axis(P, keep, np.take_along_axis(A, keep, axis=1), axis=1)
    A = np.maximum(P, P.T)
    d = A.sum(axis=1) + 1e-9
    L = np.eye(m) - A / np.sqrt(np.outer(d, d))                          # normalised Laplacian
    w, V = np.linalg.eigh(L)
    kmax = min(max_speakers, m - 1)
    if n_speakers > 0:
        k = min(n_speakers, m)
    else:
        gaps = np.diff(w[:kmax + 1])                                     # gap after the k-th smallest eigenvalue -> k speakers
        k = int(np.argmax(gaps)) + 1
    if k <= 1:
        return np.zeros(m, dtype=int)
    E = V[:, :k]
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    from scipy.cluster.vq import kmeans2
    best, best_cost = None, np.inf
    for seed in range(6):
        cent, lab = kmeans2(E, k, minit="++", seed=seed)
        cost = float(((E - cent[lab]) ** 2).sum())
        if cost < best_cost:
            best, best_cost = lab, cost
    lab = np.asarray(best)
    if n_speakers <= 0 and fold > 0 and weights is not None:             # a cluster with hardly any speech is noise: fold into the nearest
        while len(set(lab)) > 1:
            ids = list(set(lab)); tot = weights.sum()
            small = [i for i in ids if weights[lab == i].sum() / tot < fold]
            if not small:
                break
            i = min(small, key=lambda s: weights[lab == s].sum())
            c = X[lab == i].mean(axis=0)
            j = max((j for j in ids if j != i), key=lambda s: float(X[lab == s].mean(axis=0) @ c))
            lab[lab == i] = j
    return lab


def smooth(labels: np.ndarray) -> np.ndarray:
    """A single part that disagrees with identical neighbours on both sides is almost always an error."""
    out = labels.copy()
    for i in range(1, len(out) - 1):
        if out[i - 1] == out[i + 1] != out[i]:
            out[i] = out[i - 1]
    return out


def fix_overlaps(words: list[tuple[float, str]], spk: list[int], src: list[int] | None, near: float = 0.8) -> list[int]:
    """Video calls recognised as two sides (src: 0 = microphone, 1 = computer, per word): while both sides talk at once, the speaker
    segments (worked out from the one mixed recording) belong to the louder voice, so the quieter side's words would be given the wrong
    speaker.  Such a word takes the speaker of the nearest word of ITS OWN side that wasn't talked over."""
    if not src or len(src) != len(words):
        return spk
    times = [t for t, _w in words]
    over = [k in (0, 1) and any(src[j] == 1 - k and abs(times[j] - t) <= near for j in range(max(0, i - 40), min(len(words), i + 40)))
            for i, (t, k) in enumerate(zip(times, src))]
    out = list(spk)
    for i in range(len(words)):
        if not over[i]:
            continue
        best, gap = None, 30.0
        for j in range(len(words)):
            if src[j] == src[i] and not over[j] and abs(times[j] - times[i]) < gap:
                best, gap = j, abs(times[j] - times[i])
        if best is not None:
            out[i] = spk[best]
    return out


def diarize(words: list[tuple[float, str]], audio: np.ndarray, embed: Callable[[np.ndarray], np.ndarray | None], n_speakers: int = 0,
            progress: Callable[[str], None] | None = None, me: np.ndarray | None = None, me_threshold: float = 0.45,
            src: list[int] | None = None) -> dict:
    """words = [(start seconds, word)], audio = the whole recording (16 kHz mono float32).  Returns
    {"speakers": {"1": "Speaker 1", ...}, "turns": [{"t": seconds, "spk": 1, "text": "..."}]}."""
    if not words:
        return {"speakers": {}, "turns": []}
    parts, word_part = build_parts(words)
    vecs, ok = [], []
    for k, (a, b) in enumerate(parts):
        if b - a < PART_MIN:                                                      # widen short parts around their centre
            mid = (a + b) / 2
            a, b = mid - PART_MIN / 2, mid + PART_MIN / 2
        s0, s1 = max(0, int(a * RATE)), min(len(audio), int(b * RATE))
        e = embed(audio[s0:s1]) if s1 - s0 > RATE * 0.5 else None
        ok.append(e is not None)
        vecs.append(e if e is not None else np.zeros(256, dtype=np.float32))
        if progress and k % 40 == 0:
            progress(f"Working out who is speaking: {k * 100 // max(1, len(parts))}%")
    vecs = np.asarray(vecs, dtype=np.float32)
    ok = np.asarray(ok)
    lab_all = np.zeros(len(parts), dtype=int)
    if ok.sum() >= 2:
        dur = np.array([b - a for a, b in parts])
        lab = cluster(vecs[ok], dur[ok], n_speakers)
        lab_all[ok] = lab
        if (~ok).any():                                                           # parts too short to measure: take the previous part's speaker
            last = int(lab_all[ok][0])
            for i in range(len(parts)):
                if ok[i]:
                    last = int(lab_all[i])
                else:
                    lab_all[i] = last
        lab_all = smooth(lab_all)
    # number speakers in order of first appearance
    order: dict[int, int] = {}
    for p in word_part:
        order.setdefault(int(lab_all[p]), len(order) + 1)
    names = {str(v): f"Speaker {v}" for v in order.values()}
    if me is not None and ok.sum() >= 2:                                          # the speaker who sounds like YOU (voice-matching profile)
        best, best_sim = None, me_threshold
        for raw, num in order.items():
            sel = (lab_all == raw) & ok
            if sel.any():
                c = vecs[sel].mean(axis=0)
                sim = float(c @ me / (np.linalg.norm(c) * np.linalg.norm(me) + 1e-9))
                if sim > best_sim:
                    best, best_sim = num, sim
        if best is not None:
            names[str(best)] = "You"
    return {"speakers": names, "turns": _turns(words, fix_overlaps(words, [order[int(lab_all[p])] for p in word_part], src), absorb=True)}


def embed_windows(segs: list[tuple[float, float, int]], audio: np.ndarray, embed: Callable[[np.ndarray], np.ndarray | None],
                  progress: Callable[[str], None] | None = None, win: float = 3.0) -> list[tuple[float, float, np.ndarray | None]]:
    """[(start, end, voiceprint)] - every segment from the neural segmentation cut into windows of at most ~3 s, each with its own voiceprint
    (None when too short to measure).  Windows under a second are measured on a slightly wider stretch of audio."""
    out = []
    for k, (a, b, _s) in enumerate(segs):
        n = max(1, math.ceil((b - a) / win))
        for j in range(n):
            wa, wb = a + (b - a) * j / n, a + (b - a) * (j + 1) / n
            ma, mb = (wa, wb) if wb - wa >= 1.0 else ((wa + wb) / 2 - 0.5, (wa + wb) / 2 + 0.5)
            s0, s1 = max(0, int(ma * RATE)), min(len(audio), int(mb * RATE))
            out.append((wa, wb, embed(audio[s0:s1]) if s1 - s0 > RATE * 0.5 else None))
        if progress and k % 50 == 0:
            progress(f"Comparing voices: {k * 100 // max(1, len(segs))}%")
    return out


def group_windows(wins: list[tuple[float, float, np.ndarray | None]], n_speakers: int = 0, distance: float = NEURAL_DISTANCE,
                  method: str = "avg", fold: float = NEURAL_FOLD) -> list[tuple[float, float, int]]:
    """Group the windows into speakers (average-linkage clustering on the voiceprints) and return [(start, end, speaker)], neighbouring
    windows of one speaker joined.  Windows that couldn't be measured take the speaker of the window before them."""
    ok = [i for i, w in enumerate(wins) if w[2] is not None]
    if len(ok) < 2:
        return [(a, b, 0) for a, b, _ in wins]
    vecs = np.asarray([wins[i][2] for i in ok], dtype=np.float32)
    dur = np.array([wins[i][1] - wins[i][0] for i in ok])
    lab = np.zeros(len(wins), dtype=int)
    lab[ok] = spectral_cluster(vecs, n_speakers, weights=dur) if method == "spectral" else cluster(vecs, dur, n_speakers, distance, fold)
    last = lab[ok[0]]
    okset = set(ok)
    for i in range(len(wins)):
        if i in okset:
            last = lab[i]
        else:
            lab[i] = last
    out: list[tuple[float, float, int]] = []
    for (a, b, _v), s in zip(wins, lab):
        if out and out[-1][2] == int(s) and a - out[-1][1] < 0.6:
            out[-1] = (out[-1][0], b, int(s))
        else:
            out.append((a, b, int(s)))
    return out


def _turns(words: list[tuple[float, str]], spk: list[int], absorb: bool) -> list[dict]:
    """Group consecutive words of one speaker into turns.  absorb = a stray 1-2 word turn between two turns of the same speaker is
    taken to be a mistake of the (rough) built-in method and merged into them; the neural method's short interjections are kept."""
    turns: list[dict] = []
    for i, (t, w) in enumerate(words):
        if turns and turns[-1]["spk"] == spk[i] and not (t - turns[-1]["t"] > TURN_BREAK and turns[-1]["text"].endswith((".", "?", "!"))):
            turns[-1]["text"] += " " + w
            turns[-1]["words"] += 1
        else:
            turns.append({"t": round(t, 2), "spk": spk[i], "text": w, "words": 1})
    i = 1
    while absorb and i < len(turns) - 1:
        if turns[i]["words"] <= 2 and turns[i - 1]["spk"] == turns[i + 1]["spk"] != turns[i]["spk"]:
            turns[i - 1]["text"] += " " + turns[i]["text"] + " " + turns[i + 1]["text"]
            turns[i - 1]["words"] += turns[i]["words"] + turns[i + 1]["words"]
            del turns[i:i + 2]
        else:
            i += 1
    for t in turns:
        t.pop("words", None)
    return turns


def assign_words(words: list[tuple[float, str]], segs: list[tuple[float, float, int]]) -> list[int]:
    """The speaker of every word, from segments [(start, end, speaker)] (which may overlap).  A word inside several segments takes the one
    that started last (the person who just began talking); a word in a gap takes the nearest segment within 1.5 s, else the previous word's speaker."""
    out, prev = [], segs[0][2] if segs else 0
    for t, _w in words:
        m = t + 0.15
        inside = [sg for sg in segs if sg[0] <= m <= sg[1]]
        if inside:
            prev = max(inside, key=lambda sg: sg[0])[2]
        elif segs:
            near = min(segs, key=lambda sg: min(abs(m - sg[0]), abs(m - sg[1])))
            if min(abs(m - near[0]), abs(m - near[1])) <= 1.5:
                prev = near[2]
        out.append(prev)
    return out


def diarize_segments(words: list[tuple[float, str]], segs: list[tuple[float, float, int]], audio: np.ndarray | None = None,
                     embed: Callable[[np.ndarray], np.ndarray | None] | None = None, me: np.ndarray | None = None,
                     me_threshold: float = 0.45, wins: list | None = None, src: list[int] | None = None) -> dict:
    """Same result as diarize(), from segments produced by the neural method (sherpa_diar.segments)."""
    if not words:
        return {"speakers": {}, "turns": []}
    raw = assign_words(words, segs)
    order: dict[int, int] = {}
    for r in raw:
        order.setdefault(r, len(order) + 1)
    names = {str(v): f"Speaker {v}" for v in order.values()}
    if me is not None and wins:                                                    # YOU, from the voiceprints already measured (no audio needed)
        mids = [((a + b) / 2 - 0.15, "") for a, b, _v in wins]
        who = assign_words(mids, segs) if segs else [0] * len(wins)
        best, best_sim = None, me_threshold
        for r, num in order.items():
            vs = [v for (a, b, v), s in zip(wins, who) if s == r and v is not None]
            if len(vs) >= 2:
                c = np.mean(vs, axis=0)
                sim = float(c @ me / (np.linalg.norm(c) * np.linalg.norm(me) + 1e-9))
                if sim > best_sim:
                    best, best_sim = num, sim
        if best is not None:
            names[str(best)] = "You"
    elif me is not None and embed is not None and audio is not None:               # the speaker who sounds like YOU (voice-matching profile)
        best, best_sim = None, me_threshold
        for r, num in order.items():
            clips = [audio[int(a * RATE):int(b * RATE)] for a, b, sp in segs if sp == r and b - a >= 1.0][:8]
            e = embed(np.concatenate(clips)[:RATE * 40]) if clips else None
            if e is not None:
                sim = float(e @ me / (np.linalg.norm(e) * np.linalg.norm(me) + 1e-9))
                if sim > best_sim:
                    best, best_sim = num, sim
        if best is not None:
            names[str(best)] = "You"
    return {"speakers": names, "turns": _turns(words, fix_overlaps(words, [order[r] for r in raw], src), absorb=False)}


def you_by_source(result: dict, mic: np.ndarray, pc: np.ndarray, frame: float) -> dict:
    """A recording that has the computer's sound too (a video call): the speaker heard mostly through YOUR microphone is "You", the others
    came through the computer.  `mic` / `pc` = how loud each side was, per `frame` seconds.  Only applied when the call side really had
    speech; otherwise the result is returned unchanged."""
    turns = result.get("turns") or []
    if not turns or not len(mic):
        return result
    votes: dict[int, list[int]] = {}
    for i, t in enumerate(turns):
        a = float(t["t"])
        b = float(turns[i + 1]["t"]) if i + 1 < len(turns) else a + max(1.0, 0.4 * len(t["text"].split()))
        v = votes.setdefault(int(t["spk"]), [0, 0])
        for k in range(int(a / frame), min(len(mic), int(b / frame) + 1)):
            m, p = float(mic[k]), float(pc[k])
            if max(m, p) < 0.01:
                continue
            if m > 2 * p:
                v[0] += 1
            elif p > 2 * m:
                v[1] += 1
    if sum(v[1] for v in votes.values()) < 8:                                      # (hardly anything came through the computer: not a call)
        return result
    share = {spk: v[0] / (v[0] + v[1]) for spk, v in votes.items() if v[0] + v[1] >= 8}
    best = max(share, key=share.get) if share else None
    if best is None or share[best] < 0.7:
        return result
    names = dict(result["speakers"])
    for k, name in list(names.items()):
        if name == "You" and int(k) != best:
            names[k] = f"Speaker {k}"                                              # (the voice profile picked someone who was on the call)
    names[str(best)] = "You"
    return {**result, "speakers": names}


def speaker_shares(result: dict) -> dict[str, float]:
    """Each speaker's share (0-1) of the spoken words."""
    n: dict[str, int] = {}
    for t in result["turns"]:
        n[str(t["spk"])] = n.get(str(t["spk"]), 0) + len(t["text"].split())
    tot = sum(n.values()) or 1
    return {k: v / tot for k, v in n.items()}


def merge_speakers(result: dict, merges: dict) -> dict:
    """merges = {"3": "1"}: speaker 3 is really speaker 1.  Their turns are relabelled and neighbouring turns of one speaker joined."""
    merges = {str(a): str(b) for a, b in merges.items() if str(a) != str(b)}
    for _ in range(len(merges) + 1):                                           # follow chains (3 -> 2 -> 1)
        merges = {a: merges.get(b, b) for a, b in merges.items()}
    turns: list[dict] = []
    for t in result["turns"]:
        spk = int(merges.get(str(t["spk"]), t["spk"]))
        if turns and turns[-1]["spk"] == spk and not (t["t"] - turns[-1]["t"] > TURN_BREAK and turns[-1]["text"].endswith((".", "?", "!"))):
            turns[-1]["text"] += " " + t["text"]
        else:
            turns.append({"t": t["t"], "spk": spk, "text": t["text"]})
    names = {k: v for k, v in result["speakers"].items() if k not in merges}
    return {"speakers": names, "turns": turns}


def save_windows(folder: Path, wins: list) -> None:
    """Keep the measured voiceprints next to the transcript: re-labelling speakers later (another speaker count, ...) then takes seconds
    and needs neither the audio nor the neural network."""
    n = len(wins)
    vecs = np.zeros((n, 256), dtype=np.float32)
    ok = np.zeros(n, dtype=bool)
    for i, (_a, _b, v) in enumerate(wins):
        if v is not None:
            vecs[i], ok[i] = v, True
    np.savez_compressed(folder / "voiceprints.npz", starts=np.array([w[0] for w in wins], dtype=np.float32),
                        ends=np.array([w[1] for w in wins], dtype=np.float32), vecs=vecs, ok=ok)


def load_windows(folder: Path) -> list | None:
    try:
        z = np.load(folder / "voiceprints.npz")
        return [(float(a), float(b), (v if o else None)) for a, b, v, o in zip(z["starts"], z["ends"], z["vecs"], z["ok"])]
    except (OSError, ValueError, KeyError):
        return None


def render(result: dict) -> str:
    """The transcript with speaker names, one paragraph per turn."""
    names = result["speakers"]
    lines = [f"[{stamp(t['t'])}] {names.get(str(t['spk']), 'Speaker ' + str(t['spk']))}: {t['text']}" for t in result["turns"]]
    return "\n\n".join(lines) + "\n"


def save(folder: Path, result: dict) -> str:
    """Write turns.json and transcript_speakers.txt in the recording's folder; returns the text."""
    (folder / "turns.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), "utf-8")
    text = render(result)
    (folder / "transcript_speakers.txt").write_text(text, "utf-8")
    return text


def load(folder: Path) -> dict | None:
    try:
        return json.loads((folder / "turns.json").read_text("utf-8"))
    except (OSError, ValueError):
        return None
