"""Step 1: log band energies of all segments and averaged PSDs of the normal-class files."""
import os
import time

from _cli import ROOT, parser

from diffchannel.config import load_config, work_dir
from diffchannel.prepare import PREPARE

if __name__ == "__main__":
    p = parser(__doc__, evaluation=False, file_split=False)
    p.add_argument("--raw", nargs="+", default=None, help="folder(s) of the measured signals (default: data/<dataset>)")
    args = p.parse_args()
    started = time.time()
    cfg = load_config(args.dataset)
    raw = args.raw or [os.path.join(ROOT, "data", args.dataset)]
    table = PREPARE[args.dataset](cfg, raw, work_dir(args.work, args.dataset))
    print(f"{args.dataset}: {table['file'].nunique()} files, {len(table)} segments, {time.time() - started:.1f} s")
