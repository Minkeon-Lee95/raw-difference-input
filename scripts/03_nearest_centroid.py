"""Step 3: nearest centroid classifier, 0-shot to 10-shot."""
from _cli import evaluation_arguments, parser

from diffchannel import evaluate
from diffchannel.store import Store

if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    cfg, inputs, sources, seeds, shots = evaluation_arguments(args)
    evaluate.run_ncc(Store(cfg, args.work, args.file_split), args.results, inputs, sources, seeds, shots, args.force)
