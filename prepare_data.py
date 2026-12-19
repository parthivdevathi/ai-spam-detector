
import pandas as pd
import os

folder = os.path.dirname(os.path.abspath(__file__))

file_path = os.path.join(folder, "SMSSpamCollection")

data = pd.read_csv(
    file_path,
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)

print("Original dataset rows:", len(data))

data.to_csv(
    os.path.join(folder, "sms_dataset.csv"),
    index=False
)

print("New dataset created successfully!")
print("Total messages:", len(data))
print(data.head())
