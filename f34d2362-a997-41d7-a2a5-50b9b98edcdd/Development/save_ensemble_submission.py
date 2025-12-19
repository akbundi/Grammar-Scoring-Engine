import pandas as pd
import numpy as np
import os

print("=== CREATING ENSEMBLE SUBMISSION FILE ===\n")

# Create submission dataframe
ensemble_submission_df = pd.DataFrame({
    'filename': test_df['filename'],
    'label': ensemble_all_test_predictions
})

print(f"✓ Submission DataFrame created")
print(f"  • Shape: {ensemble_submission_df.shape}")
print(f"  • Columns: {list(ensemble_submission_df.columns)}")

# Preview
print(f"\n=== Submission Preview ===")
print(ensemble_submission_df.head(10).to_string(index=False))
print("...")
print(ensemble_submission_df.tail(5).to_string(index=False))

# Save to CSV
ensemble_submission_path = 'submission_ensemble.csv'
ensemble_submission_df.to_csv(ensemble_submission_path, index=False)

ensemble_file_size = os.path.getsize(ensemble_submission_path)

print(f"\n✓ Submission file saved: {ensemble_submission_path}")
print(f"✓ File size: {ensemble_file_size} bytes")

# Verify file
verify_df = pd.read_csv(ensemble_submission_path)
print(f"\n=== Verification ===")
print(f"✓ File readable: Yes")
print(f"✓ Shape matches: {verify_df.shape == ensemble_submission_df.shape}")
print(f"✓ Total predictions: {len(verify_df)}")
print(f"✓ Expected: 197")
print(f"✓ Match: {'YES ✓' if len(verify_df) == 197 else 'NO ✗'}")

# Compare with previous submission
if os.path.exists('submission.csv'):
    old_submission = pd.read_csv('submission.csv')
    print(f"\n=== Comparison with Previous Submission ===")
    print(f"Old submission columns: {old_submission.columns.tolist()}")
    
    # Get old predictions - handle different column names
    if 'label' in old_submission.columns:
        old_preds = old_submission['label']
    elif 'predicted_score' in old_submission.columns:
        old_preds = old_submission['predicted_score']
    else:
        old_preds = old_submission.iloc[:, 1]  # Second column
    
    print(f"Old submission predictions (first 5): {old_preds.head().tolist()}")
    print(f"New ensemble predictions (first 5): {verify_df['label'].head().tolist()}")
    
    # Calculate difference
    old_mean = old_preds.mean()
    new_mean = verify_df['label'].mean()
    old_std = old_preds.std()
    new_std = verify_df['label'].std()
    
    print(f"\nOld (Ridge) - Mean: {old_mean:.3f}, Std: {old_std:.3f}")
    print(f"New (Ensemble) - Mean: {new_mean:.3f}, Std: {new_std:.3f}")
    print(f"Mean difference: {new_mean - old_mean:.3f}")
else:
    print(f"\n⚠ Previous submission.csv not found for comparison")

print(f"\n{'='*60}")
print(f"✓ ENSEMBLE SUBMISSION COMPLETE!")
print(f"{'='*60}")
print(f"\n📊 FINAL RESULTS SUMMARY:")
print(f"  • Ensemble Type: {best_ensemble_name}")
print(f"  • CV RMSE: {best_ensemble_cv_rmse:.4f}")
print(f"  • Target: < 0.688 (best individual model)")
print(f"  • Improvement: {(0.688 - best_ensemble_cv_rmse)*1000:.1f} points")
print(f"  • Success: {'YES ✓' if best_ensemble_cv_rmse < 0.688 else 'NO ✗'}")
print(f"  • Correlation: {best_ensemble_correlation:.4f}")
print(f"  • Test predictions: {len(ensemble_all_test_predictions)}")
print(f"  • Submission file: {ensemble_submission_path}")
print(f"{'='*60}")
