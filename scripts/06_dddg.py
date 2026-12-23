"""Step 6: DDDG (GPU). Needs third_party/dddg, see third_party/README.md."""
from _cli import evaluation_arguments, parser

from diffchannel import evaluate
from diffchannel.store import Store

if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    cfg, inputs, sources, seeds, shots = evaluation_arguments(args)
    from diffchannel import dddg
    import torch
    torch.set_num_threads(args.threads)
    evaluate.run_supervised(dddg, "dddg", Store(cfg, args.work, args.file_split), args.results, inputs, sources, seeds, shots, args.device, args.force)
