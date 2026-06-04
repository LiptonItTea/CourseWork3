import pandas as pd
import os
from PIL import Image
import PIL

df = pd.read_csv("./med/train/radiology/traindata.csv")
df["name"] = "E:/Notebooks/siglip2/med/train/radiology/images/" + df["name"].astype(str)

for i, row in df.iterrows():
    path = row["name"]

    if not os.path.exists(path):
        # print(path)
        df = df.drop(i)
        continue

    try:
        Image.open(path)
    except PIL.UnidentifiedImageError:
        df = df.drop(i)
        continue
df.to_csv("./normalized_train_med.csv", index=False)