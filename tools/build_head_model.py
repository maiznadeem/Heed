"""Join the CLIP embedding model and one head into a model pair the app can load.

The training run writes `clip_embed.onnx` (frame -> unit embedding) and `clip_heads.json` (one small linear
head per blend, alpha 0 = class descriptions only, alpha 1 = trained on the photos). This appends the chosen
head to the graph, so the result has the app's contract: frames -> logits.

    python tools/build_head_model.py EMBED.onnx HEADS.json ALPHA models/driver_language
"""
import json
import pathlib
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def main(embed_path, heads_path, alpha, out_stem):
    spec = json.loads(pathlib.Path(heads_path).read_text(encoding="utf-8"))
    head = spec["heads"][str(float(alpha))]
    model = onnx.load(embed_path)
    g = model.graph
    old = g.output[0].name
    for node in g.node:                                   # the embedding stops being the graph's output
        node.output[:] = ["embedding" if o == old else o for o in node.output]
    g.initializer.append(numpy_helper.from_array(np.asarray(head["W"], np.float32).T.copy(), "head_w"))
    g.initializer.append(numpy_helper.from_array(np.asarray(head["b"], np.float32), "head_b"))
    g.node.append(helper.make_node("MatMul", ["embedding", "head_w"], ["head_mm"]))
    g.node.append(helper.make_node("Add", ["head_mm", "head_b"], ["logits"]))
    del g.output[:]
    g.output.append(helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", len(head["b"])]))
    onnx.checker.check_model(model)
    out = pathlib.Path(out_stem)
    onnx.save(model, str(out.with_suffix(".onnx")))
    a = float(alpha)
    kind = ("class descriptions only" if a == 0 else "trained on the photos only" if a == 1
            else f"blend {a:g} of the trained head")
    out.with_suffix(".json").write_text(json.dumps(dict(
        model=f"CLIP ViT-B/16, frozen, {kind}", file=out.with_suffix(".onnx").name, input_name="frames",
        output_name="logits", input="float32 NCHW RGB 0..255, frame squashed to size x size (bilinear)", size=224,
        classes=spec["classes"], labels=spec["labels"],
        # the fitted temperature comes from competition predictions, so the description-only head does not use it
        temperature=1.0 if a == 0 else head["temperature"],
        held_out_driver_accuracy=head["held_out_driver_accuracy"], alpha=a,
        uses_competition_data=a != 0), indent=1), encoding="utf-8")
    print("wrote", out.with_suffix(".onnx"), out.with_suffix(".json"))


if __name__ == "__main__":
    main(*sys.argv[1:5])
