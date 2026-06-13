import os

DATASET_DIR = r"D:\\KAMPUS\\gemastik25\\Data\\dataRaw"
INDEX_FILE = r"D:\\KAMPUS\\gemastik25\\Data\\dataRaw\\v2020-other-PL"


for item in os.listdir(INDEX_FILE):
    print(item)