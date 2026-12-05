# diagnose_D.py
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from xgboost import XGBClassifier
from controlled_experiment import load, split_unseen_file, PARAMS, DATA

X, y, files = load(DATA)
tr, te = split_unseen_file(X, y, files, 42)

le = LabelEncoder().fit(y[tr])
te = te[np.isin(y[te], le.classes_)]
model = XGBClassifier(**PARAMS, random_state=42)
model.fit(X.iloc[tr], le.transform(y[tr]))
pred = le.inverse_transform(model.predict(X.iloc[te]))

print(classification_report(y[te], pred, zero_division=0))

diag = pd.DataFrame({"label": y, "file": files})
tr_df, te_df = diag.iloc[tr], diag.iloc[te]

print("\nTRAIN files per class:")
print(tr_df.groupby("label")["file"].nunique())
print("\nTEST files per class:")
print(te_df.groupby("label")["file"].nunique())

print("\nTEST files per technique (sirf woh jinki saari files test mein hain):")
tech_all = pd.Series(files).str.split("/").str[0]
tech_tr = pd.Series(files[tr]).str.split("/").str[0]
tech_te = pd.Series(files[te]).str.split("/").str[0]
fully_test = sorted(set(tech_te) - set(tech_tr))
print(fully_test)