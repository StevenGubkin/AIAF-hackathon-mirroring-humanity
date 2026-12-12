"""Talk to the trained voices: pick one of the 100 members of Congress and let the model continue your text.

Loads Qwen3-0.6B plus the trained shared update (speakers.pt, from `masks.py --mode lines`), and for the chosen member
sets every attention/MLP matrix to W0 + mask_k * delta (merged once per switch, so generation runs at base-model speed).
Everything stays local; the weights are never uploaded (*.pt is git-ignored).

Outputs are SYNTHETIC: a small model that invents facts, imitating a style. They are not quotes.

usage:
  python speak.py                                   # interactive
  python speak.py --who sanders --prompt "Mr. President, the American people"
  python speak.py --compare sanders,paul --prompt "Mr. President, the problem is that the"

interactive commands:  :who <name>   :compare <name>,<name>,...   :base   :list [filter]
                       :temp <x>     :len <tokens>   :n <samples>   :seed <int>   :help   :quit
"""
import argparse, csv, os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from masks import TARGETS  # noqa: E402

DEFAULT_CKPT = os.path.join(HERE, "runs", "lines_w", "speakers.pt")
PARTY = {100: "D", 200: "R", 328: "I"}
# names members went by, where Voteview gives only the legal first name (keyed by the Voteview-derived name)
KNOWN_AS = {"Bernard Sanders": "Bernie Sanders", "Ronald Paul": "Ron Paul", "Thomas Delay": "Tom DeLay",
            "Chester Lott": "Trent Lott", "James Thurmond": "Strom Thurmond", "Ronald Wyden": "Ron Wyden",
            "Samuel Nunn": "Sam Nunn", "Thomas Daschle": "Tom Daschle", "William Frist": "Bill Frist",
            "Charles Grassley": "Chuck Grassley", "Russell Feingold": "Russ Feingold", "Joseph Lieberman": "Joe Lieberman",
            "Richard Armey": "Dick Armey", "Thomas Lantos": "Tom Lantos", "James Inhofe": "Jim Inhofe",
            "Michael Thompson": "Mike Thompson", "Philip Crane": "Phil Crane", "James Exon": "Jim Exon",
            "William Archer": "Bill Archer", "Michael Castle": "Mike Castle", "James Leach": "Jim Leach",
            "Eugene Shaw": "Clay Shaw", "Christopher Smith": "Chris Smith", "Christopher Shays": "Chris Shays",
            "James Hansen": "Jim Hansen", "Norman Dicks": "Norm Dicks", "Kenneth Bentsen": "Ken Bentsen",
            "William Roth": "Bill Roth", "Thomas Petri": "Tom Petri", "James Traficant": "Jim Traficant",
            "Constance Morella": "Connie Morella", "James McGovern": "Jim McGovern", "Melvin Watt": "Mel Watt",
            "Robert Dornan": "Bob Dornan", "Robert Andrews": "Rob Andrews", "Robert Byrd": "Robert C. Byrd",
            "James Clyburn": "Jim Clyburn",
            "Charles Stenholm": "Charlie Stenholm"}
BANNER = "[SYNTHETIC: a 0.6B model imitating the Congressional Record speeches of {who}. Not a real quote.]"


def display_name(bioname):
    """'MCCONNELL, Addison Mitchell (Mitch)' -> 'Mitch McConnell'; 'ARCHER, William Reynolds, Jr.' -> 'William Archer'."""
    import re
    last, _, rest = bioname.partition(", ")
    nick = re.search(r"\(([^)]+)\)", rest)
    given = [w for w in re.sub(r"\(.*?\)", "", rest).split(",")[0].split() if not re.fullmatch(r"[A-Z]\.", w)]
    first = nick.group(1) if nick else (given[0] if given else "")
    last = " ".join(w.capitalize() for w in last.split())
    last = re.sub(r"\b(Mc|Mac)([a-z])", lambda m: m.group(1) + m.group(2).upper(), last)
    return f"{first} {last}".strip()


def members_table(path):
    """bioguide -> (display name, party, state, chamber), from the member's latest Voteview row."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            b = r["bioguide_id"]
            if not b or (b in out and int(r["congress"]) < out[b][0]):
                continue
            name = display_name(r["bioname"])
            out[b] = (int(r["congress"]), name, PARTY.get(int(float(r["party_code"])), "?"), r["state_abbrev"],
                      r["chamber"])
    return {b: v[1:] for b, v in out.items()}


class Voices:
    def __init__(self, ckpt, model_name=None, device=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        d = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert d["mode"] == "lines", "speak.py supports the GF(32) lines checkpoint"
        self.dev = device or ("mps" if torch.backends.mps.is_available() else
                              "cuda" if torch.cuda.is_available() else "cpu")
        name = model_name or d["model"]
        self.tok = AutoTokenizer.from_pretrained(name)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16)
        self.model.to(self.dev).eval()
        self.spk = d["train_spk"]
        self.masks = d["masks"].to(self.dev)                    # (n, Q, Q), [beta_out, alpha_in]
        Q = self.masks.shape[-1]
        self.layers = []                                        # (linear, W0, delta)
        for li, layer in enumerate(self.model.model.layers):
            for pname, parent in (("self_attn", layer.self_attn), ("mlp", layer.mlp)):
                for t in TARGETS:
                    if hasattr(parent, t):
                        lin = getattr(parent, t)
                        delta = d["params"][f"model.layers.{li}.{pname}.{t}.delta"].to(self.dev)
                        self.layers.append((lin, lin.weight.data.clone(), delta))
        assert len(self.layers) == len(d["params"]), "checkpoint and model layers do not match"
        self.Q, self.current = Q, None
        meta = members_table(os.path.join(HERE, "voteview", "members.csv"))
        self.info = {b: meta.get(b, (b, "?", "?", "?")) for b in self.spk}
        self.legal = {b: i[0] for b, i in self.info.items()}
        self.info = {b: (KNOWN_AS.get(i[0], i[0]),) + tuple(i[1:]) for b, i in self.info.items()}

    def label(self, b):
        if b is None:
            return "base model (no voice)"
        n, p, s, c = self.info[b]
        return f"{n} ({p}-{s}, {c})"

    def find(self, q):
        """Match a name fragment, bioguide id or list number to trained members."""
        q = q.strip()
        if q.isdigit() and 1 <= int(q) <= len(self.spk):
            return [self.spk[int(q) - 1]]
        if q.upper() in self.spk:
            return [q.upper()]
        hits = [b for b in self.spk if q.lower() in (self.info[b][0] + " " + self.legal[b]).lower()]
        exact = [b for b in hits if self.info[b][0].lower().split()[-1] == q.lower()]   # "frank" -> Barney Frank
        return exact if len(hits) > 1 and len(exact) == 1 else hits

    @torch.no_grad()
    def use(self, b):
        """Merge member b's voice into the weights (None = base model)."""
        if b == self.current:
            return
        Q = self.Q
        for lin, w0, delta in self.layers:
            if b is None:
                lin.weight.data.copy_(w0)
                continue
            out_f, in_f = w0.shape
            m = self.masks[self.spk.index(b)]
            dm = (delta.view(Q, out_f // Q, Q, in_f // Q) * m[:, None, :, None].to(delta.dtype)).view(out_f, in_f)
            lin.weight.data.copy_(w0 + dm)
        self.current = b

    @torch.no_grad()
    def complete(self, prompt, n=1, tokens=120, temp=0.8, top_p=0.95, seed=0, stream=True):
        from transformers import TextStreamer
        ids = self.tok(prompt, return_tensors="pt").input_ids.to(self.dev)
        outs = []
        for i in range(n):
            torch.manual_seed(seed + i)
            streamer = TextStreamer(self.tok, skip_prompt=True, skip_special_tokens=True) if stream else None
            if stream:
                print(prompt, end="", flush=True)
            g = self.model.generate(ids, max_new_tokens=tokens, do_sample=temp > 0, temperature=max(temp, 1e-5),
                                    top_p=top_p, pad_token_id=self.tok.eos_token_id, streamer=streamer)
            outs.append(self.tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True))
            if stream and i < n - 1:
                print("\n  ---")
        return outs


def run(v, who, prompt, a):
    for b in who:
        v.use(b)
        print("\n" + BANNER.format(who=v.label(b)) if b else "\n[base Qwen3-0.6B, no voice]")
        v.complete(prompt, n=a.n, tokens=a.tokens, temp=a.temp, seed=a.seed)
        print()


def pick(v, q):
    hits = v.find(q)
    if not hits:
        print(f"  no trained member matches {q!r} (try :list)")
    elif len(hits) > 1:
        print("  several match: " + "; ".join(f"{v.spk.index(b) + 1}. {v.label(b)}" for b in hits[:12]))
    else:
        return hits[0]


def interactive(v, a):
    who = [pick(v, a.who)] if a.who else []
    who = [w for w in who if w]
    print("Type a prompt to continue it. :who <name> picks a voice, :compare a,b runs several, :list shows all, :help.")
    while True:
        tag = ", ".join(v.info[b][0] if b else "base" for b in who) or "no voice chosen"
        try:
            line = input(f"\n[{tag}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); return
        if not line:
            continue
        if line.startswith(":"):
            cmd, _, arg = line[1:].partition(" ")
            if cmd in ("q", "quit", "exit"):
                return
            elif cmd == "who":
                w = pick(v, arg); who = [w] if w else who
                if w: print("  voice: " + v.label(w))
            elif cmd == "compare":
                ws = [pick(v, x) for x in arg.split(",") if x.strip()]
                if ws and all(ws):
                    who = ws; print("  comparing: " + "; ".join(v.label(w) for w in ws))
                else:
                    print("  voices unchanged")
            elif cmd == "base":
                who = [None]
            elif cmd == "list":
                for i, b in enumerate(v.spk, 1):
                    if not arg or arg.lower() in v.label(b).lower():
                        print(f"  {i:3d}. {v.label(b)}")
            elif cmd in ("temp", "len", "n", "seed"):
                try:
                    setattr(a, {"temp": "temp", "len": "tokens", "n": "n", "seed": "seed"}[cmd],
                            float(arg) if cmd == "temp" else int(arg))
                    print(f"  temp {a.temp}, length {a.tokens} tokens, {a.n} sample(s), seed {a.seed}")
                except ValueError:
                    print("  needs a number")
            else:
                print(__doc__.split("interactive commands:")[1])
            continue
        if not who:
            print("  pick a voice first, e.g. :who sanders   (or :base)"); continue
        run(v, who, line, a)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=os.environ.get("SPEAKERS_PT", DEFAULT_CKPT))
    ap.add_argument("--who", help="member name fragment, bioguide id or list number")
    ap.add_argument("--compare", help="comma-separated members (add 'base' for the base model)")
    ap.add_argument("--prompt", help="text to continue; omit for interactive mode")
    ap.add_argument("--tokens", type=int, default=120)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--n", type=int, default=1, help="samples per voice")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list", action="store_true", help="list the 100 voices and exit")
    ap.add_argument("--device")
    a = ap.parse_args()
    if not os.path.exists(a.ckpt):
        sys.exit(f"checkpoint not found: {a.ckpt}\n(set --ckpt or SPEAKERS_PT; it is trained by masks.py --mode lines)")
    print("loading voices...", flush=True)
    v = Voices(a.ckpt, device=a.device)
    print(f"{len(v.spk)} voices on {v.dev}", flush=True)
    if a.list:
        for i, b in enumerate(v.spk, 1):
            print(f"{i:3d}. {v.label(b)}")
        return
    if a.prompt is None:
        return interactive(v, a)
    names = (a.compare or a.who or "").split(",")
    names = [x.strip() for x in names if x.strip()]
    who = [None if x.lower() == "base" else pick(v, x) for x in names]
    if not names or any(w is None and x.lower() != "base" for w, x in zip(who, names)):
        sys.exit("choose voices with --who or --compare (see --list)")
    run(v, who, a.prompt, a)


if __name__ == "__main__":
    main()
