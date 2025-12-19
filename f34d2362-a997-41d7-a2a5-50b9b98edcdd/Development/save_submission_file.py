import pandas as pd

print("=== CREATING SUBMISSION FILE ===\n")

# Create submission dataframe with proper format
submission_df = pd.DataFrame({
    'audio_id': test_filenames_full,
    'predicted_score': all_test_predictions
})

# Verify format
print("Submission file structure:")
print(f"✓ Columns: {list(submission_df.columns)}")
print(f"✓ Shape: {submission_df.shape}")
print(f"\nFirst 10 rows:")
print(submission_df.head(10))

# Validate data
print(f"\n=== VALIDATION ===")
print(f"✓ Total predictions: {len(submission_df)}")
print(f"✓ Expected: 197")
print(f"✓ All scores in valid range [1.0, 5.0]: {submission_df['predicted_score'].between(1.0, 5.0).all()}")
print(f"✓ No missing values: {submission_df.isna().sum().sum() == 0}")

# Summary statistics
print(f"\n=== SUBMISSION STATISTICS ===")
print(f"Score range: [{submission_df['predicted_score'].min():.3f}, {submission_df['predicted_score'].max():.3f}]")
print(f"Mean score: {submission_df['predicted_score'].mean():.3f}")
print(f"Median score: {submission_df['predicted_score'].median():.3f}")
print(f"Std dev: {submission_df['predicted_score'].std():.3f}")

# Save to CSV
submission_path = 'submission.csv'
submission_df.to_csv(submission_path, index=False)

print(f"\n✓ Submission file saved to: {submission_path}")

# Verify file
import os
if os.path.exists(submission_path):
    file_size = os.path.getsize(submission_path)
    print(f"✓ File size: {file_size} bytes")
    print(f"\n{'='*60}")
    print(f"🎉 SUBMISSION READY!")
    print(f"{'='*60}")
else:
    print("❌ Error: File not saved correctly")
