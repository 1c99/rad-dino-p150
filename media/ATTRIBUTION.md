# media/: sources and licences

Renders of this package's output on the shipped samples, written by `code/scripts/make_demo.py --backend cpu_fp32` on 2026-10-23. No raw dataset file other than the two shipped samples is used.

| file | source | licence | changes | size | backend, profile, simulator |
|---|---|---|---|---|---|
| `rad_dino_cxr_normal_cpu_fp32.png` | Kermany pediatric chest X-ray, validation split, `NORMAL2-IM-1437-0001.jpeg` (the shipped sample `code/tt_rad_dino/samples/cxr_normal.jpeg`) | CC BY 4.0 | resized and centre-cropped to 518 x 518 as the encoder sees it; patch-token PCA and CLS-similarity maps of this package's output added beside it | 211 kB, 1586x598 | cpu_fp32, no profile, no simulator |
| `rad_dino_cxr_pneumonia_cpu_fp32.png` | Kermany pediatric chest X-ray, validation split, `person1946_bacteria_4874.jpeg` (the shipped sample `code/tt_rad_dino/samples/cxr_pneumonia.jpeg`) | CC BY 4.0 | resized and centre-cropped to 518 x 518 as the encoder sees it; patch-token PCA and CLS-similarity maps of this package's output added beside it | 238 kB, 1586x598 | cpu_fp32, no profile, no simulator |

Image source: Kermany, Daniel; Zhang, Kang; Goldbaum, Michael (2018), "Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification", Mendeley Data, V2, doi:[10.17632/rscbjbr9sj.2](https://doi.org/10.17632/rscbjbr9sj.2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via the Hugging Face mirror `hf-vision/chest-xray-pneumonia@c1a67c18df1a52ec332ffc00418f4eaa61a9f2bc`. The renders are released under CC BY 4.0 with the same attribution.

Research use only. These images are not for diagnosis.
