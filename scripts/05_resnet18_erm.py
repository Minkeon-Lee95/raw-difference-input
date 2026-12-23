"""Step 5: ResNet18-ERM (GPU). Needs third_party/udtl/resnet18_1d.py."""
from _cli import evaluation_arguments, parser

from diffchannel import evaluate
from diffchannel.store import Store

if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    cfg, inputs, sources, seeds, shots = evaluation_arguments(args)
    from diffchannel import resnet18_erm
    import torch
    torch.set_num_threads(args.threads)
    evaluate.run_supervised(resnet18_erm, "resnet18_erm", Store(cfg, args.work, args.file_split), args.results, inputs, sources, seeds, shots,
                            args.device, args.force)
