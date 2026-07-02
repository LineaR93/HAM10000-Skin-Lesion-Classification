# Dataset Layout

The project expects the HAM10000 / ISIC 2018 Task 3 files in this structure:

```text
data/
└── raw/
    ├── HAM10000_metadata.csv
    ├── HAM10000_images_part_1/
    │   ├── ISIC_0024306.jpg
    │   └── ...
    └── HAM10000_images_part_2/
        ├── ISIC_0030000.jpg
        └── ...
```

`src/data.py` reads the metadata, validates the seven original diagnosis codes, resolves each image path, and writes:

```text
outputs/metrics/splits.csv
```

## Labels

The target column used by the project is `label`, copied from the HAM10000 `dx` field after validation.

| Label | Meaning |
| --- | --- |
| `akiec` | Actinic keratoses / intraepithelial carcinoma |
| `bcc` | Basal cell carcinoma |
| `bkl` | Benign keratosis-like lesion |
| `df` | Dermatofibroma |
| `mel` | Melanoma |
| `nv` | Melanocytic nevus |
| `vasc` | Vascular lesion |

No binary remapping is used.

## Split Policy

When `lesion_id` exists, the split is group-aware:

- one lesion group cannot appear in more than one split;
- group labels are assigned by the most frequent diagnosis inside the group;
- stratification is used when each class has enough groups.

## License and Citation

Do not commit the full HAM10000 image folders or metadata to this repository. The repository includes only the small `samples/` demo subset. The ISIC 2018 training data uses a CC-BY-NC license and must be cited when reused.

Required dataset citation:

```text
Tschandl, P., Rosendahl, C. & Kittler, H. The HAM10000 dataset,
a large collection of multi-source dermatoscopic images of common
pigmented skin lesions. Scientific Data 5, 180161,
doi:10.1038/sdata.2018.161 (2018).
```

ISIC 2018 challenge citation:

```text
Codella, N. et al. Skin Lesion Analysis Toward Melanoma Detection 2018:
A Challenge Hosted by the International Skin Imaging Collaboration (ISIC).
arXiv:1902.03368.
```

## Update Split File

```powershell
python src/data.py
```
