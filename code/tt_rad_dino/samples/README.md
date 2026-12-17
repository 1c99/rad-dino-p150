# Samples

> **Release v0.2.** The `*.reference.json` files described here are not in this release. Accuracy check v2
> results are in `docs/ACCURACY.md`.


Two pediatric chest X-rays and what the fp32 CPU reference returns for each. The server smoke test and the API tests read them.

| file | source | licence | sha256 |
|---|---|---|---|
| `cxr_normal.jpeg` | Kermany pediatric chest X-ray, validation split, `NORMAL2-IM-1437-0001.jpeg` | CC BY 4.0 | `a73c06abbb473b57c90374424f86f0d7876bdbdb5c3ed8c681e4bd6f09778c38` |
| `cxr_pneumonia.jpeg` | Kermany pediatric chest X-ray, validation split, `person1946_bacteria_4874.jpeg` | CC BY 4.0 | `8bbf92ad61e43b7ff8c12eff396594cfbc631e4a1daff80deba3d929f6199cb0` |

Both files are byte-identical copies of the images in the Hugging Face mirror [`hf-vision/chest-xray-pneumonia`](https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia) at revision `c1a67c18df1a52ec332ffc00418f4eaa61a9f2bc`, written by `code/scripts/make_samples.py`. No pixels were changed.

Original dataset: Kermany, Daniel; Zhang, Kang; Goldbaum, Michael (2018), "Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification", Mendeley Data, V2, doi:[10.17632/rscbjbr9sj.2](https://doi.org/10.17632/rscbjbr9sj.2). Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The images are deidentified pediatric radiographs from Guangzhou Women and Children's Medical Center.

Each `<name>.reference.json` holds the output of the fp32 CPU reference of `microsoft/rad-dino` (MIT) at revision `110cbc18d5133582e320b43d53bf5c44e410c936`: the full 768-value CLS embedding, patch-token summaries, and the pneumonia probe output of `../probe/pneumonia_probe.json`. Its `probe.file` field names the file the probe was fit into before it was copied to `probe/`; the two files are byte-identical.

Research use only. These samples and outputs are not for diagnosis.
