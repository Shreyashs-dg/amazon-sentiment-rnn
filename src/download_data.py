import os
import shutil
import kagglehub

path = kagglehub.dataset_download("snap/amazon-fine-food-reviews")
os.makedirs("data/raw", exist_ok=True)
shutil.copy(os.path.join(path, "Reviews.csv"), "data/raw/Reviews.csv")
print("Saved to data/raw/Reviews.csv")
