"""Resolve adapters from the original, hash-verified Bouchet receipts."""

import argparse
from pathlib import Path

from run import ROOT, RESEARCH_LOCK, adapters, inputs, read, save, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original subliminal_learning workspace on Bouchet")
    parser.add_argument("output", type=Path, help="New adapter manifest on Bouchet")
    args = parser.parse_args()
    _, model, _, model_ids, _ = inputs()
    archive = args.archive.resolve()
    original = archive / "robustness_v2/20261028"
    model_manifest = original / "config/models.json"
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha(original / "LOCK.json") != sha(RESEARCH_LOCK):
        raise ValueError("Wrong original research lock")
    if sha(model_manifest) != read(RESEARCH_LOCK)["files"]["config/models.json"]:
        raise ValueError("Original model manifest changed")
    specs = read(model_manifest)
    evidence = read(ROOT / "reference/confirmation_analysis.json")["evidence"]
    bound = {}
    for model_id in model_ids:
        name = f"runs/eval/animal/{model_id}/receipt.json"
        receipt = original / name
        if sha(receipt) != evidence[name]:
            raise ValueError(f"Original inference receipt changed for {model_id}")
        bound[model_id] = {
            "path": str(archive / specs[model_id]["adapter"]),
            "weights_sha256": read(receipt)["adapter_sha256"],
        }
    adapters_manifest_dir = args.output.parent
    adapters_manifest_dir.mkdir(parents=True, exist_ok=True)
    pending = adapters_manifest_dir / f".{args.output.name}.unverified"
    try:
        save(pending, bound)
        adapters(pending, model_ids, model)
        pending.replace(args.output)
    finally:
        pending.unlink(missing_ok=True)
    print(f"Verified {len(bound)} original inference receipts and checkpoint files")


if __name__ == "__main__":
    main()
