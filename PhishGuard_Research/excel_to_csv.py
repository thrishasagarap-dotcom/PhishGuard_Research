import pandas as pd

# 1. Load the Excel file
df = pd.read_excel("Mapping_File.xlsx")

# 2. Print columns to verify names (Check Data_Dictionary.xlsx if needed)
print("Columns:", df.columns)

# 3. Rename the columns to match your project's requirements
# Replace 'YOUR_URL_COLUMN_NAME' and 'YOUR_LABEL_COLUMN_NAME' with the actual names from the Excel file
df = df.rename(columns={
    "YOUR_URL_COLUMN_NAME": "URL", 
    "YOUR_LABEL_COLUMN_NAME": "label"
})

# 4. Keep only the URL and label columns
df = df[["URL", "label"]]

# 5. Drop any missing values or duplicates (safety first)
df = df.dropna(subset=["URL", "label"]).drop_duplicates(subset=["URL"])

# 6. FLIP THE LABELS! 
# CompPhish uses 0=Legitimate, 1=Phishing.
# Your config expects 0=Phishing, 1=Legitimate.
df["label"] = 1 - df["label"]

# 7. Save as CSV in your project folder
df.to_csv("data/external/compphish.csv", index=False)

print(f"Success! Saved {len(df)} rows to data/external/compphish.csv")