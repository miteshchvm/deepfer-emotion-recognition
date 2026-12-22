"""Notebook cells, Part 2: transfer learning, test evaluation, selection and error analysis."""
from __future__ import annotations


def add(md, code) -> None:
    # ===================================================================== TRANSFER
    md(r"""
### ML Model - 3: Transfer learning

## 6. Transfer learning with MobileNetV3-Small

**Why transfer learning?** FER2013 has about 25,000 training images, which is not much for learning general visual features from random weights. A network pretrained on ImageNet-1K already has filters for edges, corners, textures and object parts, and fine-tuning often needs fewer epochs than training from scratch.

**Why MobileNetV3-Small?** The brief asks for real-time recognition, and this network is designed for fast devices. With a new head of 149,511 parameters for seven classes it has 1,076,519 parameters and needs about 0.06 GFLOPs at 224×224. ResNet18 has 11.7 million parameters and needs about 1.8 GFLOPs. I timed a ResNet18 with a stride-1 first layer at 39 seconds per epoch at 64×64 and 86 seconds at 96×96 on an idle GPU, and at more than two minutes when three jobs shared the GPU. That was too slow for my budget, so larger backbones are left for future work.

**Adaptation.** The grayscale face is copied to three channels, enlarged to 96×96 and normalised with the ImageNet statistics. The original head is replaced by `Linear(576→256) → Hardswish → Dropout(0.3) → Linear(256→7)`. I compare two ways to train it:

1. **Frozen backbone (linear probe).** Only the new head is trained, for 4 epochs with a learning rate of 1e-3. This shows how useful the ImageNet features are for expressions without any adaptation.
2. **Partial fine-tuning.** The last five feature blocks (`features[8:13]`) and the head are trained for 6 epochs with AdamW. The learning rate is 1e-3 for the head and 1.5e-4 for the backbone, with cosine annealing and label smoothing 0.05. The earlier blocks stay frozen.

The difference between the two shows what adapting the features to faces is worth.
""")

    code(r'''
# ----------------------------------------------------------------------------- MobileNetV3-Small: linear probe
probe = M.build_model("mobilenet_v3_small", pretrained=True).to(DEVICE)
probe_modules = M.configure_finetune(probe, "mobilenet_v3_small", "frozen")
print(f"Linear probe, trainable modules: {probe_modules}; trainable params {M.count_parameters(probe, True):,} / {M.count_parameters(probe):,}")

mnet_train_loader = D.make_loader(train, D.build_transforms("transfer", train=True, image_size=C.IMG_SIZE_TRANSFER), batch_size=BATCH, shuffle=True, seed=C.SEED)
mnet_val_loader = D.make_loader(val, D.build_transforms("transfer", train=False, image_size=C.IMG_SIZE_TRANSFER), batch_size=256, shuffle=False)

probe_opt = T.make_optimizer(probe, "mobilenet_v3_small", lr=1e-3, weight_decay=1e-4)
probe_sched = torch.optim.lr_scheduler.CosineAnnealingLR(probe_opt, T_max=EPOCHS_PROBE, eta_min=1e-5)
mnet_crit = T.make_criterion(label_smoothing=0.05, device=DEVICE)
print(f"\nTraining MobileNetV3-Small linear probe for {EPOCHS_PROBE} epochs ...")
res_probe = T.train_model(probe, mnet_train_loader, mnet_val_loader, epochs=EPOCHS_PROBE, device=DEVICE,
                          criterion=mnet_crit, optimizer=probe_opt, scheduler=probe_sched,
                          selection_metric="macro_f1", patience=4)
print(f"Probe: best epoch {res_probe['best_epoch']} · val macro-F1 {res_probe['best_score']:.4f} · {res_probe['elapsed_seconds']:.0f}s")
torch.save({"arch": "mobilenet_v3_small", "kind": "transfer", "image_size": C.IMG_SIZE_TRANSFER, "state_dict": res_probe["best_state"], "classes": list(C.CLASSES), "tta": ["id", "flip"], "seed": C.SEED, "best_epoch": int(res_probe["best_epoch"])}, MODELS / "mobilenet_probe.pt")
''')

    code(r'''
# ----------------------------------------------------------------------------- MobileNetV3-Small: partial fine-tune
mnet = M.build_model("mobilenet_v3_small", pretrained=True).to(DEVICE)
mnet_modules = M.configure_finetune(mnet, "mobilenet_v3_small", "partial")
print(f"Partial fine-tune, trainable modules: {mnet_modules}; trainable params {M.count_parameters(mnet, True):,} / {M.count_parameters(mnet):,}")

mnet_opt = T.make_optimizer(mnet, "mobilenet_v3_small", lr=1e-3, weight_decay=1e-4, backbone_lr_mult=0.15)
mnet_sched = torch.optim.lr_scheduler.CosineAnnealingLR(mnet_opt, T_max=EPOCHS_MNET, eta_min=1e-5)
print(f"\nFine-tuning MobileNetV3-Small for {EPOCHS_MNET} epochs (head lr 1e-3, backbone lr 1.5e-4) ...")
res_mnet = T.train_model(mnet, mnet_train_loader, mnet_val_loader, epochs=EPOCHS_MNET, device=DEVICE,
                         criterion=mnet_crit, optimizer=mnet_opt, scheduler=mnet_sched,
                         selection_metric="macro_f1", patience=4)
print(f"Fine-tuned: best epoch {res_mnet['best_epoch']} · val macro-F1 {res_mnet['best_score']:.4f} · {res_mnet['elapsed_seconds']:.0f}s")
torch.save({"arch": "mobilenet_v3_small", "kind": "transfer", "image_size": C.IMG_SIZE_TRANSFER, "state_dict": res_mnet["best_state"], "classes": list(C.CLASSES), "tta": ["id", "flip"], "seed": C.SEED, "best_epoch": int(res_mnet["best_epoch"])}, MODELS / "mobilenet_finetune.pt")
''')

    code(r'''
# validation predictions (id + flip TTA) for probe and fine-tuned model
probe_val = T.predict_frame(probe, val, "transfer", image_size=C.IMG_SIZE_TRANSFER, device=DEVICE, tta=("id", "flip"), return_views=True)
mnet_val = T.predict_frame(mnet, val, "transfer", image_size=C.IMG_SIZE_TRANSFER, device=DEVICE, tta=("id", "flip"), return_views=True)
probe_val_id = E.compute_metrics(probe_val["y_true"], probe_val["views"]["id"].argmax(1), probe_val["views"]["id"])
probe_val_tta = E.compute_metrics(probe_val["y_true"], probe_val["prob"].argmax(1), probe_val["prob"])
mnet_val_id = E.compute_metrics(mnet_val["y_true"], mnet_val["views"]["id"].argmax(1), mnet_val["views"]["id"])
mnet_val_tta = E.compute_metrics(mnet_val["y_true"], mnet_val["prob"].argmax(1), mnet_val["prob"])
ens_val_prob = (cnn_val["prob"] + mnet_val["prob"]) / 2
ens_val = E.compute_metrics(y_val, ens_val_prob.argmax(1), ens_val_prob)

print(f"Linear probe      : val acc {probe_val_tta['accuracy']:.4f} / macro-F1 {probe_val_tta['macro_f1']:.4f} (TTA)")
print(f"MobileNet FT      : val acc {mnet_val_tta['accuracy']:.4f} / macro-F1 {mnet_val_tta['macro_f1']:.4f} (TTA)")
print(f"CNN + MobileNet   : val acc {ens_val['accuracy']:.4f} / macro-F1 {ens_val['macro_f1']:.4f} (TTA ensemble)")

# ----------------------------------------------------------------------------- Figure 9: transfer curves
hp, hm = pd.DataFrame(res_probe["history"]), pd.DataFrame(res_mnet["history"])
save_csv(hp, "mobilenet_probe_history.csv"); save_csv(hm, "mobilenet_finetune_history.csv")
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
axes[0].plot(hm["epoch"], hm["train_loss"], marker="o", ms=3.5, color=TEAL, label="fine-tune train")
axes[0].plot(hm["epoch"], hm["val_loss"], marker="o", ms=3.5, color=CORAL, label="fine-tune validation")
axes[0].plot(hp["epoch"], hp["val_loss"], marker="s", ms=3.5, color=GREY, ls="--", label="linear probe validation")
axes[0].set_xlabel("epoch")
axes[0].set_ylabel("cross-entropy loss")
axes[0].set_title("(a) Loss: probe vs fine-tune")
axes[0].legend(fontsize=8.2)
axes[1].plot(hm["epoch"], hm["val_acc"], marker="o", ms=3.5, color=NAVY, label="fine-tune val accuracy")
axes[1].plot(hm["epoch"], hm["val_macro_f1"], marker="o", ms=3.5, color=AMBER, label="fine-tune val macro-F1")
axes[1].plot(hp["epoch"], hp["val_acc"], marker="s", ms=3.5, color=GREY, ls="--", label="probe val accuracy")
axes[1].plot(hp["epoch"], hp["val_macro_f1"], marker="s", ms=3.5, color=TEAL, ls="--", label="probe val macro-F1")
axes[1].set_xlabel("epoch")
axes[1].set_ylabel("score")
axes[1].set_ylim(0.25, 0.75)
axes[1].set_title("(b) Validation accuracy and macro-F1")
axes[1].legend(fontsize=7.8, loc="lower right")
fig.suptitle("MobileNetV3-Small transfer: unfreezing the last five blocks lifts validation accuracy by several points", fontsize=12.0, fontweight="bold", y=1.03)
fig.tight_layout()
savefig(fig, "fig_09_transfer_curves.png")

RESULTS["probe"] = {"arch": "mobilenet_v3_small", "mode": "frozen", "trainable_params": M.count_parameters(probe, True),
                    "total_params": M.count_parameters(probe), "epochs": EPOCHS_PROBE, "best_epoch": res_probe["best_epoch"],
                    "elapsed_seconds": res_probe["elapsed_seconds"], "history": res_probe["history"],
                    "val_id": bundle(probe_val_id), "val_tta": bundle(probe_val_tta)}
RESULTS["transfer"] = {"arch": "mobilenet_v3_small", "mode": "partial", "trainable_params": M.count_parameters(mnet, True),
                       "total_params": M.count_parameters(mnet), "epochs": EPOCHS_MNET, "best_epoch": res_mnet["best_epoch"],
                       "elapsed_seconds": res_mnet["elapsed_seconds"], "history": res_mnet["history"],
                       "val_id": bundle(mnet_val_id), "val_tta": bundle(mnet_val_tta),
                       "backbone_lr": 1.5e-4, "head_lr": 1e-3, "image_size": C.IMG_SIZE_TRANSFER}
RESULTS["ensemble"] = {"val": bundle(ens_val)}
''')

    md(r"""
##### 1. Why did you pick the specific chart?

**Training curves (Figures 7 to 9).** Lines show whether a model is still improving and whether training and validation move apart.

##### 2. What is/are the insight(s) found from the chart?

The CNN's last epoch (15) is its best. It gained <<last_gain>> points of validation accuracy over the epoch before, and there is no sign of overfitting. The fine-tuned MobileNet was also still improving at epoch 6. At epoch 6 the CNN without augmentation is ahead (<<noaug6>> against <<aug6>>), so this test does not show a benefit from augmentation.

##### 3. Will the gained insights help creating a positive business impact?

Yes. They show where more training time could pay off. A 60-epoch run of the CNN would take about <<cnn60>> minutes at the logged mean of <<cnn_epoch_s>> seconds per epoch, and it would need a new learning-rate schedule from the start. I did not make that run.
""")

    # ===================================================================== TEST EVALUATION
    md(r"""
## 7. Test evaluation, model selection, TTA and ensemble

I fixed the selection rule before looking at the test set:

1. The candidates are DeepFER-CNN and the fine-tuned MobileNetV3-Small. The one with the better macro-F1 on validation, with flip TTA, is selected. The frozen MobileNet and the CNN without augmentation are there for comparison only.
2. All models are then scored on the 7,066 test images in the same way. The test set is never used to choose epochs, thresholds or architectures.
3. A second score is reported for the 6,575 clean test images.

**Test-time augmentation (TTA).** Each image is scored twice, once as it is and once mirrored, and the two results are averaged. This doubles the number of forward passes. Section 12.1 compares the results with and without it.

**Ensemble.** I also average the results of the CNN and MobileNet with equal weights. This needs twice the work of a single model, so it is only useful if it is more accurate.

**Metrics.** Accuracy and macro-F1 are the main numbers. I add weighted-F1, precision and recall per class, the confusion matrix, the expected calibration error (ECE), 95% bootstrap intervals and a paired bootstrap that compares models on the same images.
""")

    code(r'''
# ----------------------------------------------------------------------------- test predictions for every model
def test_predict(model, kind, size, tta=("id", "flip")):
    r = T.predict_frame(model, test, kind, image_size=size, device=DEVICE, tta=tta, return_views=True)
    return r

test_runs = {
    "cnn": test_predict(cnn, "cnn", C.IMG_SIZE_NATIVE),
    "mnet": test_predict(mnet, "transfer", C.IMG_SIZE_TRANSFER),
    "probe": test_predict(probe, "transfer", C.IMG_SIZE_TRANSFER),
    "noaug": test_predict(cnn_noaug, "cnn", C.IMG_SIZE_NATIVE, tta=("id",)),
}
test_runs["ensemble"] = {"prob": (test_runs["cnn"]["prob"] + test_runs["mnet"]["prob"]) / 2, "y_true": y_test}

metrics_test = {}
for key, r in test_runs.items():
    metrics_test[key] = E.compute_metrics(y_test, r["prob"].argmax(1), r["prob"])

clean_mask = ~test["seen_in_train"].to_numpy()
seen_mask = test["seen_in_train"].to_numpy()
metrics_test_clean = {k: E.compute_metrics(y_test[clean_mask], r["prob"].argmax(1)[clean_mask], r["prob"][clean_mask]) for k, r in test_runs.items()}
maj_clean = E.compute_metrics(y_test[clean_mask], np.full(int(clean_mask.sum()), maj_class))
hog_test_clean = E.compute_metrics(y_test[clean_mask], hog_pred_test[clean_mask])

# validation metrics used for selection (TTA)
val_metrics_by_key = {"cnn": cnn_val_tta, "mnet": mnet_val_tta, "probe": probe_val_tta, "noaug": noaug_val, "ensemble": ens_val}

# ----------------------------------------------------------------------------- model comparison table
def compare_row(name, family, params, v, t, tc):
    return {
        "model": name, "family": family, "params": params,
        "val_acc": v["accuracy"], "val_macro_f1": v["macro_f1"],
        "test_acc": t["accuracy"], "test_macro_f1": t["macro_f1"], "test_weighted_f1": t["weighted_f1"],
        "test_clean_acc": tc["accuracy"], "test_clean_macro_f1": tc["macro_f1"],
    }

comp_rows = [
    compare_row("Majority (happy)", "baseline", "0", maj_val, maj_test, maj_clean),
    compare_row("HOG + LinearSVC", "classical", "6.3k", hog_val, hog_test, hog_test_clean),
]
for name, key, params, fam in [
    ("DeepFER-CNN, no augmentation", "noaug", "1.17M", "CNN (ablation)"),
    ("DeepFER-CNN + augmentation", "cnn", "1.17M", "CNN (from scratch)"),
    ("MobileNetV3-Small, linear probe", "probe", "149.5k / 1.08M", "transfer (frozen)"),
    ("MobileNetV3-Small, fine-tuned", "mnet", "915.8k / 1.08M", "transfer (fine-tuned)"),
    ("Ensemble: CNN + MobileNet (TTA)", "ensemble", f"{(M.count_parameters(cnn) + M.count_parameters(mnet)) / 1e6:.2f}M total", "ensemble"),
]:
    comp_rows.append(compare_row(name, fam, params, val_metrics_by_key[key], metrics_test[key], metrics_test_clean[key]))
comp = pd.DataFrame(comp_rows)
comp = comp.round(4)
display(comp.style.format({c: "{:.4f}" for c in comp.columns if c not in ("model", "family", "params")})
        .set_caption("Table 5, Model comparison: validation, full test (7,066) and leakage-audited test (6,575)"))

# ----------------------------------------------------------------------------- selection (validation macro-F1)
single_keys = ["cnn", "mnet"]
SEL_KEY = max(single_keys, key=lambda k: val_metrics_by_key[k]["macro_f1"])
SEL_MODEL = {"cnn": cnn, "mnet": mnet}[SEL_KEY]
SEL_NAME = {"cnn": "DeepFER-CNN + augmentation", "mnet": "MobileNetV3-Small, fine-tuned"}[SEL_KEY]
SEL_ARCH = {"cnn": "deepfer_cnn", "mnet": "mobilenet_v3_small"}[SEL_KEY]
SEL_KIND = {"cnn": "cnn", "mnet": "transfer"}[SEL_KEY]
SEL_SIZE = {"cnn": C.IMG_SIZE_NATIVE, "mnet": C.IMG_SIZE_TRANSFER}[SEL_KEY]
sel_prob = test_runs[SEL_KEY]["prob"]
sel_y = y_test
sel_pred = sel_prob.argmax(1)
sel_test = metrics_test[SEL_KEY]
sel_test_clean = metrics_test_clean[SEL_KEY]
sel_val = val_metrics_by_key[SEL_KEY]
print(f"Selected deployable model: {SEL_NAME} (validation macro-F1 {sel_val['macro_f1']:.4f})")
print(f"  test accuracy {sel_test['accuracy']:.4f} · macro-F1 {sel_test['macro_f1']:.4f} · weighted-F1 {sel_test['weighted_f1']:.4f}")
print(f"  clean-test accuracy {sel_test_clean['accuracy']:.4f} · macro-F1 {sel_test_clean['macro_f1']:.4f}")
print(f"  ensemble test accuracy {metrics_test['ensemble']['accuracy']:.4f} · macro-F1 {metrics_test['ensemble']['macro_f1']:.4f}")

# ----------------------------------------------------------------------------- Figure 10: model comparison
short = ["Majority", "HOG+SVM", "CNN no-aug", "DeepFER-CNN", "MobileNet probe", "MobileNet FT", "Ensemble"]
x = np.arange(len(comp))
w = 0.38
fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5))
colors = [GREY, GREY, AMBER, TEAL, "#8AB17D", CORAL, NAVY]
axes[0].bar(x - w / 2, comp["val_acc"], width=w, color=colors, alpha=0.45, label="validation")
axes[0].bar(x + w / 2, comp["test_acc"], width=w, color=colors, label="test (official 7,066)")
for i, v in enumerate(comp["test_acc"]):
    axes[0].text(i + w / 2, v + 0.012, f"{v*100:.1f}", ha="center", fontsize=7.2, color=NAVY)
axes[0].set_xticks(x, short, rotation=18, ha="right", fontsize=8.4)
axes[0].set_ylim(0, 0.85)
axes[0].set_ylabel("accuracy")
axes[0].set_title("(a) Accuracy: validation vs test")
axes[0].legend(fontsize=8.2, loc="upper left")
axes[0].grid(axis="x", visible=False)

axes[1].bar(x - w / 2, comp["val_macro_f1"], width=w, color=colors, alpha=0.45, label="validation")
axes[1].bar(x + w / 2, comp["test_macro_f1"], width=w, color=colors, label="test (official 7,066)")
for i, v in enumerate(comp["test_macro_f1"]):
    axes[1].text(i + w / 2, v + 0.012, f"{v*100:.1f}", ha="center", fontsize=7.2, color=NAVY)
axes[1].set_xticks(x, short, rotation=18, ha="right", fontsize=8.4)
axes[1].set_ylim(0, 0.85)
axes[1].set_ylabel("macro-F1")
axes[1].set_title("(b) Macro-F1: every emotion weighted equally")
axes[1].legend(fontsize=8.2, loc="upper left")
axes[1].grid(axis="x", visible=False)
_cnn_t = float(comp.loc[comp["model"] == "DeepFER-CNN + augmentation", "test_acc"].iloc[0])
_mnet_t = float(comp.loc[comp["model"] == "MobileNetV3-Small, fine-tuned", "test_acc"].iloc[0])
_ens_t = float(comp.loc[comp["model"] == "Ensemble: CNN + MobileNet (TTA)", "test_acc"].iloc[0])
_lead = "the from-scratch CNN" if _cnn_t >= _mnet_t else "the fine-tuned transfer model"
_cmp_title = f"Model comparison: {_lead} leads on test accuracy ({max(_cnn_t, _mnet_t)*100:.1f}%); " + (f"the under-trained transfer model trails at {_mnet_t*100:.1f}%" if _cnn_t >= _mnet_t else f"the from-scratch CNN trails at {_cnn_t*100:.1f}%")
_cmp_title += (f"; ensemble {_ens_t*100:.1f}%" if _ens_t > max(_cnn_t, _mnet_t) else f"; ensemble ({_ens_t*100:.1f}%) does not beat the single CNN")
fig.suptitle(_cmp_title, fontsize=12.2, fontweight="bold", y=1.03)
fig.tight_layout()
savefig(fig, "fig_10_model_comparison.png")

save_csv(comp, "model_comparison.csv")
RESULTS["models"] = {
    "order": ["majority", "hog", "noaug", "cnn", "probe", "mnet", "ensemble"],
    "comparison": comp.to_dict(orient="records"),
    "val": {k: bundle(v) for k, v in val_metrics_by_key.items()},
    "test": {k: bundle(v) for k, v in metrics_test.items()},
    "test_clean": {k: bundle(v) for k, v in metrics_test_clean.items()},
    "majority": {"val": bundle(maj_val), "test": bundle(maj_test), "test_clean": bundle(maj_clean)},
    "hog": {"val": bundle(hog_val), "test": bundle(hog_test), "test_clean": bundle(hog_test_clean)},
}
''')

    md(r"""
##### 1. Why did you pick the specific chart?

**Model comparison (Figure 10).** Grouped bars put every model side by side on accuracy and macro-F1, for validation and test.

##### 2. What is/are the insight(s) found from the chart?

The CNN leads with <<test>> test accuracy, <<lead>> points above HOG. The fine-tuned MobileNet reaches <<mnet>> after 6 epochs. Averaging the two gives <<ensemble>>, below the CNN alone. Macro-F1 is lower than accuracy for every model.

##### 3. Will the gained insights help creating a positive business impact?

Yes. The selected model is also cheaper to run than the ensemble, which needs twice the passes and does not score higher.
""")

    md(r"""
### Which Evaluation metrics did you consider for a positive business impact and why?

I select the model by macro-F1, because it counts every emotion equally. Recall per class shows which emotions an application can rely on. Calibration shows whether a confidence threshold can be trusted, so that the application can say it is not sure. Accuracy is reported because it is easy to understand and common in FER2013 work.

### Which ML model did you choose from the above created models as your final prediction model and why?

DeepFER-CNN with augmentation. Its validation macro-F1 is higher than that of the other candidate (<<cnn_val_f1>> against <<mnet_val_f1>>), and one pass takes about 1 ms or less.
""")

    # ===================================================================== ERROR ANALYSIS
    md(r"""
## 8. Error analysis: per-class metrics, confusion, calibration and misclassifications

One accuracy number does not show where the model fails. This section looks at the test predictions of the selected model in more detail:

- precision, recall and F1 for each emotion
- the confusion matrix, to see which emotions are mixed up
- bootstrap intervals for accuracy and macro-F1, and a paired comparison with HOG
- calibration: is the model right 80% of the time when its confidence is 0.8?
- examples of images that the model got wrong

The paired comparison also prints a line "selected - CNN". The selected model is the CNN, so that difference is zero.
""")

    code(r'''
# ----------------------------------------------------------------------------- per-class table
per_class = sel_test["per_class"].copy()
per_class["share"] = per_class["support"] / per_class["support"].sum()
display(per_class.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}", "support": "{:,}", "share": "{:.1%}"})
        .set_caption(f"Table 6, Per-class test metrics: {SEL_NAME} (n = {len(y_test):,})"))

top_conf = pd.DataFrame(sel_test["top_confusions"]).head(10)
display(top_conf.rename(columns={"true": "true emotion", "pred": "predicted", "count": "images", "share_of_true": "% of true class"})
        .style.format({"images": "{:,}", "% of true class": "{:.1%}"})
        .set_caption("Table 7: Top-10 confusions on test"))
save_csv(per_class, "per_class_metrics.csv")
save_csv(top_conf, "top_confusions.csv")

# bootstrap confidence intervals on the test set
t0 = time.perf_counter()
acc_ci = E.bootstrap_ci(y_test, sel_pred, "accuracy", n_boot=1000)
f1_ci = E.bootstrap_ci(y_test, sel_pred, "macro_f1", n_boot=1000)
print(f"Bootstrap 95% CI ({time.perf_counter()-t0:.0f}s for 2 x 1,000 resamples):")
print(f"  accuracy : {acc_ci[0]*100:.2f}%  [{acc_ci[1]*100:.2f}%, {acc_ci[2]*100:.2f}%]")
print(f"  macro-F1 : {f1_ci[0]:.4f}  [{f1_ci[1]:.4f}, {f1_ci[2]:.4f}]")

# paired bootstrap vs HOG and vs the from-scratch CNN
pair_hog = E.bootstrap_paired_diff(y_test, hog_pred_test, sel_pred, n_boot=1000)
pair_cnn = E.bootstrap_paired_diff(y_test, test_runs["cnn"]["prob"].argmax(1), sel_pred, n_boot=1000)
pair_ens = E.bootstrap_paired_diff(y_test, sel_pred, test_runs["ensemble"]["prob"].argmax(1), n_boot=1000)
print(f"Paired accuracy differences (95% CI, share of resamples in which the second model is better):")
print(f"  selected - HOG      : {pair_hog['diff']*100:+.2f} pp  [{pair_hog['ci_low']*100:+.2f}, {pair_hog['ci_high']*100:+.2f}]  p(better)={pair_hog['p_b_better']:.3f}")
print(f"  selected - CNN      : {pair_cnn['diff']*100:+.2f} pp  [{pair_cnn['ci_low']*100:+.2f}, {pair_cnn['ci_high']*100:+.2f}]  p(better)={pair_cnn['p_b_better']:.3f}")
print(f"  ensemble - selected : {pair_ens['diff']*100:+.2f} pp  [{pair_ens['ci_low']*100:+.2f}, {pair_ens['ci_high']*100:+.2f}]  p(better)={pair_ens['p_b_better']:.3f}")
''')

    code(r'''
# ----------------------------------------------------------------------------- Figure 11: selected confusion matrix
fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.3), gridspec_kw={"width_ratios": [1, 1]})
plot_confusion(sel_test["confusion"], f"{SEL_NAME}: test confusion (counts; colour = row share)", axes[0])
cm = np.asarray(sel_test["confusion"]).astype(float)
cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, square=True, cbar=False,
            xticklabels=[c.capitalize() for c in C.CLASSES], yticklabels=[c.capitalize() for c in C.CLASSES],
            annot_kws={"fontsize": 7.2}, ax=axes[1])
axes[1].set_xlabel("predicted")
axes[1].set_ylabel("true")
axes[1].set_title("Row-normalised confusion (recall on the diagonal)", fontsize=10.5)
axes[1].tick_params(labelsize=7.8)
axes[1].grid(False)
_tc_all = sel_test["top_confusions"]
_worst_rec = sel_test["per_class"].loc[sel_test["per_class"]["recall"].idxmin()]
fig.suptitle(f"Where the selected model errs: {_tc_all[0]['true']}→{_tc_all[0]['pred']}, {_tc_all[1]['true']}→{_tc_all[1]['pred']} and {_tc_all[2]['true']}→{_tc_all[2]['pred']} dominate; {_worst_rec['emotion']} has the lowest recall ({_worst_rec['recall']*100:.1f}%)", fontsize=11.4, fontweight="bold", y=1.02)
fig.tight_layout()
savefig(fig, "fig_11_confusion_matrix.png")

# ----------------------------------------------------------------------------- Figure 12: per-class metrics
fig, ax = plt.subplots(figsize=(10.6, 4.3))
xx = np.arange(len(C.CLASSES))
w = 0.26
for j, (metric, col, lab) in enumerate([("precision", TEAL, "precision"), ("recall", AMBER, "recall"), ("f1", CORAL, "F1")]):
    ax.bar(xx + (j - 1) * w, per_class[metric], width=w, color=col, label=lab)
for i, row in per_class.iterrows():
    ax.text(i, 1.015, f"n={int(row['support']):,}", ha="center", fontsize=7.6, color=GREY)
ax.set_xticks(xx, [c.capitalize() for c in C.CLASSES])
ax.set_ylim(0, 1.12)
ax.set_ylabel("score")
ax.set_title(f"Per-class test metrics: {SEL_NAME} (support above bars)")
ax.legend(fontsize=8.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.24))
ax.grid(axis="x", visible=False)
savefig(fig, "fig_12_per_class_metrics.png")
''')

    code(r'''
# ----------------------------------------------------------------------------- Figure 13: calibration
cal = E.calibration_table(y_test, sel_prob, n_bins=10)
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
axes[0].plot([0, 1], [0, 1], ls="--", color=GREY, lw=1.2, label="perfect calibration")
cal_plot = cal[cal["n"] >= 20]  # a bin with only a few images is too small to plot
axes[0].plot(cal_plot["mean_confidence"], cal_plot["accuracy"], marker="o", color=TEAL, lw=2, label=f"{SEL_NAME}")
for _, r in cal_plot.iterrows():
    axes[0].annotate(f"n={int(r['n']):,}", (r["mean_confidence"], r["accuracy"]), textcoords="offset points",
                     xytext=(0, 7), ha="center", fontsize=6.8, color=GREY)
axes[0].set_xlabel("mean predicted confidence")
axes[0].set_ylabel("observed accuracy")
axes[0].set_xlim(0.25, 1.02)
axes[0].set_ylim(0.25, 1.02)
axes[0].set_title(f"(a) Reliability diagram: ECE {sel_test['ece']:.3f}")
axes[0].legend(fontsize=8.2, loc="upper left")

conf = sel_prob.max(axis=1)
correct = sel_pred == y_test
bins = np.linspace(0.2, 1.0, 17)
axes[1].hist(conf[correct], bins=bins, color=TEAL, alpha=0.75, label="correct")
axes[1].hist(conf[~correct], bins=bins, color=CORAL, alpha=0.75, label="incorrect")
axes[1].set_xlabel("predicted confidence (top-1 probability)")
axes[1].set_ylabel("test images")
axes[1].set_title(f"(b) Confidence distribution: mean {sel_test['mean_confidence']:.2f}, {sel_test['accuracy_when_confident_80']*100:.1f}% accurate when ≥ 0.80")
axes[1].legend(fontsize=8.5)
_hi_cal = cal[cal["mean_confidence"] >= 0.7]
_cal_dir = "under-confident" if _hi_cal["accuracy"].mean() > _hi_cal["mean_confidence"].mean() else "over-confident"
fig.suptitle((f"Calibration: confidence tracks accuracy closely (ECE {sel_test['ece']:.3f}); high-confidence predictions are slightly {_cal_dir}" if sel_test["ece"] <= 0.03 else f"Calibration: the model is {_cal_dir} overall (ECE {sel_test['ece']:.3f}), use probabilities with care"), fontsize=12.0, fontweight="bold", y=1.03)
fig.tight_layout()
savefig(fig, "fig_13_calibration.png")
save_csv(cal, "calibration_table.csv")
''')

    code(r'''
# ----------------------------------------------------------------------------- Figure 14: misclassified examples
mis_idx = np.where(sel_pred != y_test)[0]
order_mis = mis_idx[np.argsort(-sel_prob[mis_idx].max(axis=1))]
chosen = []
# top-2 most confident errors per true class (up to 14), then fill with the most confident remaining
for cls in C.CLASSES:
    idx = [i for i in order_mis if y_test[i] == C.CLASS_TO_IDX[cls]][:2]
    chosen.extend(idx)
chosen = list(dict.fromkeys(chosen))
for i in order_mis:
    if len(chosen) >= 16:
        break
    if i not in chosen:
        chosen.append(i)
chosen = chosen[:16]

fig, axes = plt.subplots(4, 4, figsize=(9.8, 9.6))
for ax, i in zip(axes.ravel(), chosen):
    with Image.open(test["abs_path"].iloc[i]) as im:
        ax.imshow(np.asarray(im.convert("L")), cmap="gray", vmin=0, vmax=255)
    t, p = C.CLASSES[y_test[i]], C.CLASSES[sel_pred[i]]
    ax.set_title(f"true: {t}  →  pred: {p}\nconf {sel_prob[i].max():.2f}", fontsize=8.2,
                 color=CORAL if y_test[i] != sel_pred[i] else NAVY)
    ax.axis("off")
fig.suptitle(f"Test misclassifications, {SEL_NAME}: small faces, ambiguous expressions and label noise", fontsize=12.4, fontweight="bold", y=1.0)
fig.tight_layout(w_pad=0.6, h_pad=0.8)
savefig(fig, "fig_14_misclassified_grid.png")

mis_df = pd.DataFrame({
    "rel_path": test["rel_path"].iloc[chosen], "true": [C.CLASSES[i] for i in y_test[chosen]],
    "pred": [C.CLASSES[i] for i in sel_pred[chosen]], "confidence": sel_prob[chosen].max(axis=1),
    "seen_in_train": test["seen_in_train"].iloc[chosen].to_numpy(),
})
save_csv(mis_df, "misclassified_examples.csv")

RESULTS["selected"] = {
    "key": SEL_KEY, "name": SEL_NAME, "arch": SEL_ARCH, "kind": SEL_KIND, "image_size": SEL_SIZE,
    "params_total": int(M.count_parameters(SEL_MODEL)), "params_trainable": int(M.count_parameters(SEL_MODEL, True)),
    "tta": ["id", "flip"], "best_epoch": int({"cnn": res_cnn["best_epoch"], "mnet": res_mnet["best_epoch"]}[SEL_KEY]),
    "val": bundle(sel_val), "test": bundle(sel_test), "test_clean": bundle(sel_test_clean),
    "per_class": per_class.to_dict(orient="records"), "top_confusions": top_conf.to_dict(orient="records"),
    "ci": {"accuracy": {"point": acc_ci[0], "low": acc_ci[1], "high": acc_ci[2]},
           "macro_f1": {"point": f1_ci[0], "low": f1_ci[1], "high": f1_ci[2]}},
    "paired": {"selected_vs_hog": pair_hog, "selected_vs_cnn": pair_cnn, "ensemble_vs_selected": pair_ens},
    "calibration": cal.to_dict(orient="records"),
    "misclassified_examples": mis_df.to_dict(orient="records"),
}
''')

    md(r"""
##### 1. Why did you pick the specific chart?

**Confusion matrix, per-class bars, calibration and error grid (Figures 11 to 14).** Each one shows a kind of error that a single accuracy number hides.

##### 2. What is/are the insight(s) found from the chart?

*Happy* (<<happy>> recall) and *surprise* (<<surprise>>) are easy. *Fear* is found <<fear>> of the time, and only <<disgust_found>> *disgust* faces are found. The largest confusion is *sad* read as *neutral* (<<sad_neutral>> faces). With a confidence of at least 0.80 the model is right <<conf80>> of the time, on <<cover80>> of the faces.

##### 3. Will the gained insights help creating a positive business impact?

Yes. They show when the model can be used: act only on confident predictions, and do not use it to detect *disgust* or *fear*. Without a threshold it would give many wrong labels, which would be a negative impact.
""")
