"""Extract what the EG2 build and server read from the google/embeddinggemma-2 checkpoint into eg2/weights/.

usage (from eg2/): ../venv/bin/python bench/prepare_weights.py
  The model comes from EG2_HF (a local snapshot directory) or, if that is unset, from the Hugging Face cache at the
  pinned revision (bench/eg2_ane.py: HF_REPO, HF_REV), downloaded on first use (not gated; HF_TOKEN optional,
  for rate limits only). The model card gives the licence as Apache 2.0; see eg2/README.md, Licence.

Writes (nothing here is committed to git; all of it is derived from the Apache-2.0 EG2 weights):
  weights/eg2-text.safetensors    the text backbone: every language_model.* tensor, prefix removed, bf16 as stored
  weights/tokenizer.json          the model's tokenizer, copied
  weights/embed_f16.npy           embed_tokens as fp16 [262144, 512] (the rows the client gathers for the text buckets)
  weights/eg2-vision.safetensors  vision_tower.* and embed_vision.* tensors, bf16 as stored
  weights/vision_pos_f32.npy      the vision position-embedding table as fp32 [2, 10240, 768] (bf16 values; fp16 would
                                  flush the small ones), read by the image path at run time
The audio tower is not extracted.
"""
import os, shutil, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eg2_ane as E  # noqa: E402

W = os.path.join(E.ROOT, "weights")


def main():
    from safetensors import safe_open
    from safetensors.torch import save_file
    src = E.hf_dir()
    os.makedirs(W, exist_ok=True)
    f = safe_open(os.path.join(src, "model.safetensors"), "pt")
    keys = list(f.keys())
    text = {k[len("language_model."):]: f.get_tensor(k) for k in keys if k.startswith("language_model.")}
    save_file(text, E.WFILE)
    # copy the bytes only: a Hugging Face cache file can be read-only, and a copied read-only mode would make a re-run
    # of this script fail with PermissionError
    if os.path.lexists(E.TOKJ):
        os.remove(E.TOKJ)
    shutil.copyfile(os.path.join(src, "tokenizer.json"), E.TOKJ)
    np.save(os.path.join(W, "embed_f16.npy"), text["embed_tokens.weight"].half().numpy())
    print(f"text: {len(text)} tensors -> {E.WFILE}; embed_f16.npy {tuple(text['embed_tokens.weight'].shape)}", flush=True)
    del text
    vis = {k: f.get_tensor(k) for k in keys if k.startswith(("vision_tower.", "embed_vision."))}
    save_file(vis, os.path.join(W, "eg2-vision.safetensors"))
    pos = vis["vision_tower.patch_embedder.position_embedding_table"].float().numpy()
    np.save(os.path.join(W, "vision_pos_f32.npy"), pos)
    print(f"vision: {len(vis)} tensors -> weights/eg2-vision.safetensors; vision_pos_f32.npy {pos.shape}", flush=True)


if __name__ == "__main__":
    main()
