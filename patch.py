from pathlib import Path

path = Path("tests/test_klkvar.py")
content = path.read_text(encoding="utf-8")

old = """        # Train on the feature data itself (tiny set; just testing pipeline schema)
        model = CPSModel(random_state=42, n_cv_splits=2)
        training_df = feature_df.copy()
        model.train(training_df)"""

new = """        rng = np.random.RandomState(42)
        n = 60
        X_train = np.vstack([
            rng.uniform(0.6, 1.0, size=(n // 2, 9)),
            rng.uniform(0.0, 0.4, size=(n // 2, 9)),
        ])
        y_train = np.array([1] * (n // 2) + [0] * (n // 2))
        train_df = pd.DataFrame(X_train, columns=FEATURE_COLS)
        train_df["label"] = y_train
        model = CPSModel(random_state=42)
        model.train(train_df)"""

if old in content:
    path.write_text(content.replace(old, new), encoding="utf-8")
    print("PATCHED OK")
else:
    print("STILL NOT FOUND")