# Model Artifacts

The repository includes the final trained model binaries used by the Streamlit demo:

- `hog_svm_7class.joblib`
- `resnet18_ham10000_7class.pth`

Expected layout:

```text
models/
├── hog_svm_7class.joblib
└── resnet18_ham10000_7class.pth
```

To recreate them from scratch, prepare `data/raw/` and run:

```powershell
python src/data.py
python src/train_hog_svm.py
python src/train_resnet.py
python src/evaluate.py
```

The full HAM10000 dataset is not included in this repository.
