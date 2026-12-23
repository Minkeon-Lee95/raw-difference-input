"""Step 4: train ProtoNet and score it from 0-shot to 10-shot."""
from _cli import evaluation_arguments, parser

from diffchannel import evaluate
from diffchannel.store import Store

if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--device", default="cpu", help="the results of the paper were computed on the CPU")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    cfg, inputs, sources, seeds, shots = evaluation_arguments(args)
    import torch
    torch.set_num_threads(args.threads)
    evaluate.run_protonet(Store(cfg, args.work, args.file_split), args.results, inputs, sources, seeds, shots, args.device, args.force)
