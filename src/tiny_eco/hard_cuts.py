"""Training-only change: clips of every length can start or end in the middle of running speech.

A first version cut only clips that the averaged weights already wrote exactly. Those are short,
so the model never saw a long clip with an abrupt edge, and long clips got worse. Here a cut may fall at any word
boundary where the two word pieces on either side of it are correctly placed: the pieces the averaged weights write
are lined up with the label, and a boundary counts when the piece before it and the piece after it both match and
sit next to each other. The words outside the cut leave the label. Nothing changes at inference.

It also has a setting for batches of long joined clips (join_clips.py). There most clips are
cut, and always near an edge, so the clip stays long and starts or stops in the middle of running speech.
"""
import random

import torch
import torch.nn.functional as F
from rapidfuzz.distance import Levenshtein

# period: cut on every Nth update. tail / front: share of the clips with a usable boundary that lose their end / start.
# min_frames: 40 ms output frames a cut clip keeps at least. min_pieces: word pieces it keeps at least.
# long_tail / long_front: the same shares for batches of joined clips.
SETTINGS = dict(period=2, tail=0.25, front=0.12, long_tail=0.6, long_front=0.4, min_frames=25, min_pieces=2, seed=5081)


class HardCuts:
    def __init__(self, sp, device, settings=SETTINGS):
        self.s = dict(settings)
        self.period = self.s["period"]
        mark = chr(0x2581)  # the piece prefix that begins a word
        self.word_start = [sp.id_to_piece(i).startswith(mark) for i in range(sp.get_piece_size())]
        self.rng = random.Random(self.s["seed"])  # its own stream: other random draws are left alone
        self.seen = [0, 0, 0, 0, 0, 0]  # clips, with a usable boundary, cut at the end, cut at the start, frames kept by cut clips, cut clips
        self.joined = [0, 0, 0]  # joined clips seen, cut, and cut ones that keep 20 s or more
        self.reported = False

    def report(self, step):
        clips, usable, tail, front, kept, changed = self.seen
        self.seen = [0, 0, 0, 0, 0, 0]
        self.reported = True
        share = lambda v: 100.0 * v / max(1, clips)
        mean = kept / max(1, changed) / 25.0
        seen, cut, long = self.joined
        self.joined = [0, 0, 0]
        return (f"Hard cuts step {step}: {share(usable):.1f}% of {clips} clips have a usable boundary, {share(tail):.1f}% cut at the end, "
                f"{share(front):.1f}% cut at the start, cut clips keep {mean:.1f} s on average | joined clips {seen}, cut {cut}, of those {long} keep 20 s or more")

    def boundaries(self, written, label):
        """Label positions k where a cut may fall, with the index of the written piece that matches label[k]."""
        found = []
        for op in Levenshtein.opcodes(written, label):
            if op.tag == "equal":
                for off in range(1, op.src_end - op.src_start):
                    k = op.dest_start + off
                    if self.word_start[label[k]]:
                        found.append((k, op.src_start + off))
        return found

    @torch.no_grad()
    def __call__(self, model, x, n, tokens, mean, std, normalise, long=False):
        """x: (B, T, 80) clean log-mel, n: (B,) lengths, tokens: list of label piece ids per clip. long: a batch of joined clips.

        Returns the new x, n and tokens, how many mel frames each clip lost at the front (a multiple of 8, so
        the teacher's 80 ms frames can follow), and which clips were cut."""
        device = x.device
        b = x.shape[0]
        none = torch.zeros(b, dtype=torch.long, device=device)
        self.seen[0] += b
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(normalise(x, n, mean, std), n)
        if isinstance(logits, tuple):
            logits = logits[0]
        out_len = model.output_lengths(n)
        path = logits.argmax(-1)
        frame = torch.arange(path.shape[1], device=device)[None, :]
        path = path.masked_fill(frame >= out_len[:, None], 0)
        first = (path != 0) & (path != F.pad(path[:, :-1], (1, 0)))  # first frame of every written piece
        last = (path != 0) & (path != F.pad(path[:, 1:], (0, 1)))    # and its last frame
        count = first.sum(1)
        width = max(int(count.max()), 1)
        spare = torch.full_like(path, width)  # everything that is not a piece goes to a spare column
        at_first = torch.where(first, first.cumsum(1) - 1, spare)
        at_last = torch.where(last, last.cumsum(1) - 1, spare)
        blank = torch.zeros(b, width + 1, dtype=torch.long, device=device)
        written = blank.scatter(1, at_first, path)[:, :width].tolist()
        start = blank.scatter(1, at_first, frame.expand(b, -1))[:, :width].tolist()
        end = blank.scatter(1, at_last, frame.expand(b, -1))[:, :width].tolist()
        counts, frames_out, lengths = count.tolist(), out_len.tolist(), n.tolist()

        cut_front, cut_end, new_tokens, cut = [0] * b, list(lengths), list(tokens), [False] * b
        s, rng = self.s, self.rng
        share_tail, share_front = (s["long_tail"], s["long_front"]) if long else (s["tail"], s["front"])
        self.joined[0] += b if long else 0
        for i in range(b):
            label = tokens[i]
            if len(label) <= s["min_pieces"] or counts[i] < 2:
                continue
            usable = self.boundaries(written[i][: counts[i]], label)
            if not usable:
                continue
            self.seen[1] += 1
            tail, front = rng.random() < share_tail, rng.random() < share_front
            if not (tail or front):
                continue
            # Half of the cuts fall in the outer third of the clip, so that long clips stay long and still get an
            # abrupt edge. The other half fall anywhere. In a batch of joined clips every cut is in the outer third.
            third = max(1, len(usable) // 3)
            one = rng.choice(usable[-third:] if long or rng.random() < 0.5 else usable)   # where the end may be cut
            other = rng.choice(usable[:third] if long or rng.random() < 0.5 else usable)  # where the start may be cut
            if tail and front:
                (kf, pf), (kt, pt) = other, one
                if kt - kf < s["min_pieces"]:
                    front = False
            elif tail:
                kt, pt = one
            else:
                kf, pf = other
            first_frame, end_frame, first_piece, end_piece = 0, frames_out[i], 0, len(label)
            if tail:
                # The audio stops between the last frame of the piece before the boundary and the first frame of the
                # piece after it. A piece shows up a little after its sound begins and a little before it ends, so
                # the cut keeps two frames after the last kept piece and stops one frame short of the next one.
                nxt = start[i][pt]
                low = min(end[i][pt - 1] + 2, nxt)
                high = max(low, nxt - 1)
                end_frame, end_piece = rng.randint(low, high), kt
            if front:
                # The audio begins on an even output frame, so the cut is a whole number of 80 ms frames.
                low = end[i][pf - 1] + 2
                low += low % 2
                high = start[i][pf]
                if high >= low:
                    first_frame, first_piece = low + 2 * rng.randrange((high - low) // 2 + 1), kf
                else:
                    front = False
            if not (tail or front) or end_frame - first_frame < s["min_frames"] or end_piece - first_piece < s["min_pieces"]:
                continue
            cut[i] = True
            cut_front[i] = 4 * first_frame
            cut_end[i] = min(4 * end_frame, lengths[i]) if tail else lengths[i]
            new_tokens[i] = label[first_piece:end_piece]
            self.seen[2] += tail
            self.seen[3] += front
            self.seen[4] += (cut_end[i] - cut_front[i]) // 4
            self.seen[5] += 1
            if long:
                self.joined[1] += 1
                self.joined[2] += cut_end[i] - cut_front[i] >= 2000
        if not any(cut):
            return x, n, tokens, none, none.bool()
        cut_front = torch.tensor(cut_front, device=device)
        new_n = torch.tensor(cut_end, device=device) - cut_front
        at_new = torch.arange(int(new_n.max()), device=device)[None, :]
        source = (at_new + cut_front[:, None]).clamp(max=x.shape[1] - 1)
        out = x.gather(1, source[:, :, None].expand(-1, -1, x.shape[2]))
        out = out.masked_fill(~(at_new < new_n[:, None])[:, :, None], 0)
        return out, new_n, new_tokens, cut_front, torch.tensor(cut, device=device)


def move_teacher(target, teach_ok, n, cut_front, cut):
    """The teacher's 80 ms frames follow a clip whose start was cut and stop where a cut clip now ends."""
    frames = target.shape[1]
    at = torch.arange(frames, device=target.device)[None, :]
    source = at + (cut_front // 8)[:, None]
    inside = source < frames
    source = source.clamp(max=frames - 1)
    limit = torch.where(cut, n // 8, torch.full_like(n, frames))
    teach_ok = teach_ok.gather(1, source) & inside & (at < limit[:, None])
    target = target.gather(1, source[:, :, None].expand(-1, -1, target.shape[2]))
    return target, teach_ok
