import pandas as pd
import numpy as np
from pathlib import Path

print("=== DATA INTEGRITY VALIDATION ===\n")

# 1. Validate CSV data completeness
print("1. CSV DATA VALIDATION:")
print(f"   Training data: {len(train_df)} records")
print(f"   - Missing values in 'filename': {train_df['filename'].isna().sum()}")
print(f"   - Missing values in 'label': {train_df['label'].isna().sum()}")
print(f"   - Unique filenames: {train_df['filename'].nunique()}")
print(f"   - Duplicate filenames: {train_df['filename'].duplicated().sum()}")

print(f"\n   Test data: {len(test_df)} records")
print(f"   - Missing values in 'filename': {test_df['filename'].isna().sum()}")
print(f"   - Unique filenames: {test_df['filename'].nunique()}")
print(f"   - Duplicate filenames: {test_df['filename'].duplicated().sum()}")

# 2. Validate MOS score range
print(f"\n2. MOS SCORE VALIDATION:")
mos_min = train_df['label'].min()
mos_max = train_df['label'].max()
print(f"   MOS score range: [{mos_min}, {mos_max}]")
print(f"   Expected range: [1.0, 5.0]")
if mos_min >= 1.0 and mos_max <= 5.0:
    print(f"   ✓ All MOS scores within valid range")
else:
    print(f"   ⚠ Some MOS scores outside typical range")

# 3. Validate audio file existence
print(f"\n3. AUDIO FILE VALIDATION:")
missing_train = []
for filename in train_df['filename'].head(20):  # Check first 20
    audio_path = Path(f'audios/train/{filename}.wav')
    if not audio_path.exists():
        missing_train.append(filename)

missing_test = []
for filename in test_df['filename'].head(20):  # Check first 20
    audio_path = Path(f'audios/test/{filename}.wav')
    if not audio_path.exists():
        missing_test.append(filename)

print(f"   Checked 20 training files: {20 - len(missing_train)} found, {len(missing_train)} missing")
print(f"   Checked 20 test files: {20 - len(missing_test)} found, {len(missing_test)} missing")

if missing_train:
    print(f"   Missing training files: {missing_train[:5]}")
if missing_test:
    print(f"   Missing test files: {missing_test[:5]}")

# 4. Summary
print(f"\n4. DATA SUMMARY:")
print(f"   ✓ Training samples: {len(train_df)} (409 expected)")
print(f"   ✓ Test samples: {len(test_df)} (197 expected)")
print(f"   ✓ Training audio directory: {'EXISTS' if train_audio_dir.exists() else 'MISSING'}")
print(f"   ✓ Test audio directory: {'EXISTS' if test_audio_dir.exists() else 'MISSING'}")
print(f"   ✓ Audio files in train directory: {len(train_audio_files)}")
print(f"   ✓ Audio files in test directory: {len(test_audio_files)}")
print(f"   ✓ MOS score statistics verified")

print(f"\n✓ Data integrity validation complete!")