"""Step 7: change of the log band energy between domains and distances of the class centroids."""
import os

from _cli import parser

from diffchannel.config import load_config
from diffchannel.input_space import band_change, centroid_distances
from diffchannel.store import Store

if __name__ == "__main__":
    p = parser(__doc__, evaluation=False)
    p.add_argument("--results", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"))
    args = p.parse_args()
    cfg = load_config(args.dataset)
    store = Store(cfg, args.work, args.file_split)
    out = os.path.join(args.results, args.dataset, args.file_split)
    os.makedirs(out, exist_ok=True)
    change = band_change(store)
    change.to_csv(os.path.join(out, "band_change.csv"), index=False)
    distances = centroid_distances(store)
    distances.to_csv(os.path.join(out, "centroid_distances.csv"), index=False)
    print(f"{cfg['title']}: the difference between the two domains is smaller in the difference channel than in both raw channels in "
          f"{int(change['difference channel is smallest'].sum())} of {len(change)} cases")
    if args.dataset == "inhouse":
        # numbers quoted in Section III-C
        row = change[(change["source"] == 1200) & (change["target"] == 1800) & (change["class"] == "N")].iloc[0]
        for channel in ("DE", "NDE", "DE-NDE"):
            print(f"  normal class, 1200 and 1800 rpm, {channel}: {row[channel]:.2f} dB above and "
                  f"{row[channel + ' below the lower limit']:.2f} dB below the lower limit")
    means = distances.groupby("input").mean(numeric_only=True).drop(columns=["source", "target", "seed"], errors="ignore")
    print(means.drop(columns=["query_set"], errors="ignore").round(3).to_string())
