"""Results quoted in the notebook text and in the report.

Every number comes from ``models/results.json``, so the text follows the results after
the notebook is run again. Some sentences also state a finding in words ("the last epoch
was the best"). ``failed_claims`` tests those findings; if it returns anything, the
wording has to be edited by hand. Run ``python scripts/facts.py`` to see both.

In the notebook text a value is written as ``<<name>>`` and filled in by ``fill``.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "models" / "results.json"
DAMAGE = {"noise": "noise", "jpeg": "JPEG compression", "blur": "blur", "lowres": "low resolution",
          "dark": "darkness", "bright": "brightness"}


def load_results() -> dict:
    return json.loads(RESULTS.read_text(encoding="utf-8"))


# Test accuracy of the earlier full runs (same seed, same settings). They are quoted to show how
# much a new run moves the result. Add the previous value here before running the notebook again.
EARLIER_RUNS = (0.6308, 0.6393, 0.6339)
RERUN_NOTE = (
    "All models were trained " + {2: "twice", 3: "three times", 4: "four times"}.get(len(EARLIER_RUNS) + 1, f"{len(EARLIER_RUNS) + 1} times")
    + " with the same seed and settings. Test accuracy was " + ", ".join(f"{x * 100:.1f}%" for x in EARLIER_RUNS[:-1]) + f" and {EARLIER_RUNS[-1] * 100:.1f}%"
    + f" in the earlier runs and {load_results()['headline']['test_accuracy'] * 100:.1f}% in the last one, which is the one reported here. The later runs were made to correct labels, chart titles and punctuation, not to improve the score."
)


def _values(R: dict) -> dict:
    H, S, T = R["headline"], R["selected"], R["models"]["test"]
    CN, NA, PR, TR = R["cnn"], R["cnn_noaug"], R["probe"], R["transfer"]
    hog = R["baselines"]["hog"]
    seen, clean = H["seen_n"], H["clean_n"]
    hog_clean = hog["test_clean"]["accuracy"]
    hog_seen = (hog["test"]["accuracy"] * H["test_n"] - hog_clean * clean) / seen
    return {
        "hog_clean": hog_clean, "hog_seen": hog_seen, "hog_gap": (hog_seen - hog_clean) * 100,
        "last_gain": (CN["history"][-1]["val_acc"] - CN["history"][-2]["val_acc"]) * 100,
        "cnn_epoch_s": sum(h["seconds"] for h in CN["history"]) / len(CN["history"]),
        "ft_epoch_s": sum(h["seconds"] for h in TR["history"]) / len(TR["history"]),
        "drop": {r["perturbation"]: -r["delta_accuracy_pp"] for r in R["robustness"]["rows"]},
        "tta": {r["config"]: r for r in R["tta_ensemble"]},
        "recall": {r["emotion"]: r for r in S["per_class"]},
        "test": T, "adapt_gain": (TR["val_tta"]["accuracy"] - PR["val_tta"]["accuracy"]) * 100,
        "noaug6": NA["val"]["accuracy"], "aug6": NA["aug_at_equal_budget"]["val_acc"],
    }


def facts(R: dict | None = None) -> dict[str, str]:
    R = R or load_results()
    H, S, LA, DM = R["headline"], R["selected"], R["latency"], R["demo"]
    CN, PR, TR = R["cnn"], R["probe"], R["transfer"]
    v = _values(R)
    p = lambda x, d=1: f"{x * 100:.{d}f}%"
    drop = {k: f"{x:.1f}" for k, x in v["drop"].items()}
    worst = sorted((k for k in v["drop"] if k != "clean"), key=lambda k: -v["drop"][k])[:3]
    hog_pair = S["paired"]["selected_vs_hog"]
    disgust = v["recall"]["disgust"]
    rate = {r["device"][:3]: r["throughput_per_s"] for r in LA["rows"] if r["stage"] == "model forward (batch=32)"}
    cnn_no, cnn_tta = v["tta"]["DeepFER-CNN: no TTA"], v["tta"]["DeepFER-CNN: flip TTA"]
    mn_no, mn_tta = v["tta"]["MobileNetV3-Small: no TTA"], v["tta"]["MobileNetV3-Small: flip TTA"]
    bins = [r for r in S["calibration"] if r["n"] >= 20]
    high = [r for r in bins if r["mean_confidence"] >= 0.7]
    under = sum(r["accuracy"] for r in high) > sum(r["mean_confidence"] for r in high)
    angry = next(f for f in DM["group"]["faces"] if f["emotion"] == "sad") if any(
        f["emotion"] == "sad" for f in DM["group"]["faces"]) else DM["group"]["faces"][-1]
    cw = R["splits"]["class_weights"]
    return {
        # accuracy
        "test": p(H["test_accuracy"]), "clean": p(H["clean_test_accuracy"]), "hog": p(H["hog_test_accuracy"]),
        "majority": p(H["majority_test_accuracy"]), "mnet": p(v["test"]["mnet"]["accuracy"]),
        "ensemble": p(H["ensemble_test_accuracy"]), "lead": f"{hog_pair['diff'] * 100:.1f}",
        "lead_lo": f"{hog_pair['ci_low'] * 100:.1f}", "lead_hi": f"{hog_pair['ci_high'] * 100:.1f}",
        "cnn_val": p(CN["val_tta"]["accuracy"]), "probe_val": p(PR["val_tta"]["accuracy"]),
        "mnet_val": p(TR["val_tta"]["accuracy"]), "cnn_val_f1": f"{CN['val_tta']['macro_f1']:.3f}",
        "mnet_val_f1": f"{TR['val_tta']['macro_f1']:.3f}", "adapt_gain": f"{v['adapt_gain']:.0f}",
        # training
        "last_gain": f"{v['last_gain']:.1f}", "noaug6": p(v["noaug6"]), "aug6": p(v["aug6"]),
        "cnn_epoch_s": f"{v['cnn_epoch_s']:.0f}", "cnn60": f"{v['cnn_epoch_s']:.0f}", "ft60": f"{v['ft_epoch_s']:.0f}",
        "cnn_min": f"{CN['elapsed_seconds'] / 60:.0f}", "run_min": f"{R['meta']['notebook_seconds'] / 60:.0f}",
        # copied images
        "seen": p(R["leakage"]["table"][0]["seen_acc"]), "gap": f"{H['leakage_seen_minus_unseen_pp']:.1f}",
        "hog_seen": p(v["hog_seen"]), "hog_clean": p(v["hog_clean"]), "hog_gap": f"{v['hog_gap']:.1f}",
        "hog_gap0": f"{v['hog_gap']:.0f}",
        # errors and confidence
        "happy": p(v["recall"]["happy"]["recall"], 0), "surprise": p(v["recall"]["surprise"]["recall"], 0),
        "fear": p(v["recall"]["fear"]["recall"], 0), "disgust": p(disgust["recall"]),
        "disgust_found": f"{round(disgust['recall'] * disgust['support'])} of {disgust['support']}",
        "sad_neutral": str(S["top_confusions"][0]["count"]),
        "conf80": p(S["test"]["accuracy_when_confident_80"]), "cover80": p(S["test"]["coverage_when_confident_80"]),
        "ece_pts": f"{H['ece'] * 100:.1f}", "high_dir": "under-confident" if under else "over-confident",
        "low_conf": p(bins[0]["mean_confidence"]), "low_acc": p(bins[0]["accuracy"]),
        "low_dir": "well calibrated" if abs(bins[0]["accuracy"] - bins[0]["mean_confidence"]) < 0.02
        else "slightly under-confident" if bins[0]["accuracy"] > bins[0]["mean_confidence"] else "slightly over-confident",
        # robustness
        **{k: drop[k] for k in DAMAGE}, "worst1": DAMAGE[worst[0]], "worst2": DAMAGE[worst[1]], "worst3": DAMAGE[worst[2]],
        "worst1_drop": drop[worst[0]], "worst2_drop": drop[worst[1]], "worst3_drop": drop[worst[2]],
        # flip averaging
        "tta_cnn": f"{(cnn_tta['test_acc'] - cnn_no['test_acc']) * 100:+.1f}",
        "tta_mnet": f"{(mn_tta['test_acc'] - mn_no['test_acc']) * 100:+.1f}",
        "tta_val": f"accuracy goes from {p(cnn_no['val_acc'])} to {p(cnn_tta['val_acc'])} and its macro-F1 from "
                   f"{cnn_no['val_macro_f1']:.3f} to {cnn_tta['val_macro_f1']:.3f}",
        # speed
        "gpu_ms": f"{H['gpu_e2e_ms']:.1f}", "cpu_ms": f"{H['cpu_e2e_ms']:.1f}", "det_ms": f"{LA['cpu_detect_ms']:.0f}",
        "gpu_b1": f"{LA['gpu_model_b1_ms']:.2f}", "cpu_b1": f"{LA['cpu_model_b1_ms']:.2f}",
        "fps_floor": str(int(min(H["gpu_fps"], H["cpu_fps"]) // 10 * 10)),
        "gpu32": f"{round(rate['GPU'], -2):,.0f}", "cpu32": f"{round(rate['CPU'], -2):,.0f}",
        # demo
        "astro": p(DM["astronaut"]["confidence"]), "astro2": f"{DM['astronaut']['second']} {p(DM['astronaut']['second_confidence'])}",
        "group": p(DM["group"]["faces"][0]["confidence"]), "group_name": DM["group"]["faces"][0]["emotion"],
        "angry_conf": f"{angry['confidence']:.2f}",
        "weights": ", ".join(f"{k} {x:.2f}" for k, x in sorted(cw.items(), key=lambda i: i[1])),
    }


def failed_claims(R: dict | None = None) -> list[str]:
    """Findings stated in words that the current results do not support."""
    R = R or load_results()
    H, S, CN, NA, PR, TR = R["headline"], R["selected"], R["cnn"], R["cnn_noaug"], R["probe"], R["transfer"]
    v = _values(R)
    d, tc = v["drop"], [(c["true"], c["pred"]) for c in S["top_confusions"][:3]]
    acc = lambda run: [h["val_acc"] for h in run["history"]]
    f1 = lambda run: [h["val_macro_f1"] for h in run["history"]]  # the selection metric
    dis = S["test"]["confusion"][1]
    claims = {
        "the CNN is the selected model": S["key"] == "cnn",
        "the CNN beats every other model on the test set": all(H["test_accuracy"] >= m["accuracy"] for m in v["test"].values()),
        "the ensemble is below the CNN": H["ensemble_test_accuracy"] < H["test_accuracy"],
        "the last CNN epoch was the best": CN["best_epoch"] == CN["epochs_run"] == CN["epochs"],
        "macro-F1 of all runs was still rising at the last epoch": all(f1(r)[-1] > f1(r)[-2] for r in (CN, PR, TR, NA)),
        "the last gain of the CNN was small": 0 < v["last_gain"] < 1,
        "no overfitting: validation accuracy is not below training accuracy": acc(CN)[-1] >= CN["history"][-1]["train_acc"] - 0.02,
        "without augmentation the CNN is ahead at epoch 6": v["noaug6"] > v["aug6"],
        "HOG has the larger gap on copied images": v["hog_gap"] > H["leakage_seen_minus_unseen_pp"] > 0,
        "the clean score is less than 1 point lower": 0 < H["test_accuracy"] - H["clean_test_accuracy"] < 0.01,
        "copied images score higher for every emotion": all(r["acc_seen"] > r["acc_unseen"] for r in R["leakage"]["per_class"]),
        "noise is the worst damage": max((k for k in d if k != "clean"), key=d.get) == "noise",
        "noise, blur and JPEG are the three worst": set(sorted((k for k in d if k != "clean"), key=lambda k: -d[k])[:3]) == {"noise", "blur", "jpeg"},
        "dark and bright cost less than 4 points": max(d["dark"], d["bright"]) < 4,
        "the calibration error is low": H["ece"] <= 0.03,
        "largest confusions: sad-neutral, fear-sad, angry-neutral": tc == [("sad", "neutral"), ("fear", "sad"), ("angry", "neutral")],
        "happy and surprise are the easiest, disgust the hardest": sorted(v["recall"], key=lambda k: -v["recall"][k]["recall"])[:2] == ["happy", "surprise"]
        and min(v["recall"], key=lambda k: v["recall"][k]["recall"]) == "disgust",
        "more than half of the disgust faces are called angry": dis[0] > sum(dis) / 2,
        "one CNN pass takes about 1 ms or less": max(R["latency"]["gpu_model_b1_ms"], R["latency"]["cpu_model_b1_ms"]) < 1.2,
        "demo: portrait is happy, largest face is surprise": R["demo"]["astronaut"]["emotion"] == "happy" and R["demo"]["group"]["faces"][0]["emotion"] == "surprise",
        "demo: the angry face is read as sad with low confidence": any(f["emotion"] == "sad" and f["confidence"] < 0.5 for f in R["demo"]["group"]["faces"]),
        "flip averaging raises test accuracy a little for both models": all(
            0 < v["tta"][f"{m}: flip TTA"]["test_acc"] - v["tta"][f"{m}: no TTA"]["test_acc"] < 0.02 for m in ("DeepFER-CNN", "MobileNetV3-Small")),
    }
    return [name for name, ok in claims.items() if not ok]


def fill(text: str, F: dict[str, str]) -> str:
    """Replace every ``<<name>>`` in the text. An unknown name is an error."""
    return re.sub(r"<<(\w+)>>", lambda m: F[m.group(1)], text)


if __name__ == "__main__":
    for key, value in facts().items():
        print(f"{key:14s} {value}")
    print("Claims that no longer hold:", failed_claims() or "none")
