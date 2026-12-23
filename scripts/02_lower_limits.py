"""Step 2: lower limit of the bands for each source domain (Table V)."""
import json

from _cli import parser

from diffchannel.config import load_config
from diffchannel.limits import criterion_db
from diffchannel.store import compute_lower_limits, limits_path

if __name__ == "__main__":
    args = parser(__doc__, evaluation=False).parse_args()
    cfg = load_config(args.dataset)
    limits = compute_lower_limits(cfg, args.work, args.file_split)
    criterion = criterion_db(cfg["bandwidth_hz"], cfg["segment_s"], cfg["hann_variance_factor"])
    with open(limits_path(args.work, args.dataset, args.file_split), "w", encoding="utf-8") as fh:
        json.dump({"dataset": args.dataset, "file_split": args.file_split, "criterion_db": criterion, "lower_limit_hz": limits}, fh, indent=1)
    print(f"{cfg['title']} ({args.file_split}), criterion {criterion:.3f} dB, upper limit {cfg['upper_limit_hz']} Hz")
    paper = cfg["paper"]["lower_limit_hz"] if args.file_split == "main" else {}
    for domain, value in limits.items():
        note = f"   paper: {paper[str(domain)]} Hz" if paper else ""
        print(f"  source domain {domain} rpm: lower limit {value} Hz{note}")
    if paper and any(paper[str(d)] != v for d, v in limits.items()):
        raise SystemExit("The lower limits differ from those of the paper.")
