"""Sections V-A and V-B (E1 and E2): detectors, exports and agreement between segmenters."""
import numpy as np

from common import read, save_json


def main():
    accuracy = read("e1_test_accuracy.csv")
    exports = read("e1_desktop_exports.csv").set_index(["model", "export"])
    point = read("e1_operating_point.csv")
    masks, cost = read("e2_mask_agreement.csv"), read("e2_segmenter_cost.csv")
    detections, matches, boxes = int(point.detections.sum()), int(point.matches.sum()), int(point.annotated.sum())
    fp16 = {}
    for model in ("yolov8s", "yolo11s", "yolo26s"):
        a, b = exports.loc[(model, "onnx_fp16_640")], exports.loc[(model, "onnx_fp32_640")]
        fp16[model] = dict(size_ratio=round(a.size_mb / b.size_mb, 3), map50_95_change=round(a.map50_95 - b.map50_95, 4))
    pairs = ["iou_u2netp_isnet", "iou_u2netp_birefnet", "iou_isnet_birefnet"]
    mean_iou = masks[pairs].mean(axis=1)
    out = dict(
        test_accuracy=accuracy.to_dict("records"),
        operating_point=dict(photographs=len(point), annotated=boxes, detections=detections, matches=matches,
                             precision=round(matches / detections, 3), recall=round(matches / boxes, 3)),
        fp16_export=fp16, segmenter_cost=cost.to_dict("records"),
        mask_agreement=dict(crops=len(masks), mean_iou_per_pair={p: round(float(masks[p].mean()), 3) for p in pairs},
                            median_of_the_mean=round(float(np.median(mean_iou)), 3), share_at_least_090_pct=round(100 * float((mean_iou >= 0.9).mean()), 1),
                            crops_with_side_at_least_150=int((masks.shorter_side >= 150).sum())),
        figure_4=masks[masks.figure_4.notna()].assign(mean_iou=mean_iou.round(3)).drop(columns=["shorter_side"] + pairs).to_dict("records"))
    save_json(out, "section5ab")
    for k, v in out.items():
        print(k, "->", v)


if __name__ == "__main__":
    main()
