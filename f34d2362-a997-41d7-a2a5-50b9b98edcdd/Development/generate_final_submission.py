import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("=== GENERATING FINAL RECOMMENDED SUBMISSION FILE ===\n")

# Create submission DataFrame with quality flags and confidence metrics
submission_final = pd.DataFrame({
    'filename': test_df['filename'],
    'label': all_predictions_voting,
    'confidence_tier': quality_flags,
    'agreement_score': all_agreement_scores,
    'prediction_std': all_confidence_std,
    'interval_lower': all_interval_lower,
    'interval_upper': all_interval_upper,
    'interval_width': all_interval_width
})

print("=== SUBMISSION FILE DETAILS ===")
print(f"Total predictions: {len(submission_final)}")
print(f"\nBy confidence tier:")
print(f"  TRUST: {trust_count} samples ({trust_count/197*100:.1f}%)")
print(f"  REVIEW: {review_count} samples ({review_count/197*100:.1f}%)")
print(f"  FLAG: {flag_count} samples ({flag_count/197*100:.1f}%)")

print(f"\nPrediction statistics:")
print(f"  Mean: {submission_final['label'].mean():.4f}")
print(f"  Std: {submission_final['label'].std():.4f}")
print(f"  Range: [{submission_final['label'].min():.3f}, {submission_final['label'].max():.3f}]")

print(f"\nConfidence metrics:")
print(f"  Mean agreement: {submission_final['agreement_score'].mean():.4f}")
print(f"  Mean prediction std: {submission_final['prediction_std'].mean():.4f}")
print(f"  Mean interval width: {submission_final['interval_width'].mean():.4f}")

# Save full version with confidence metadata
full_submission_path = 'submission_final_with_confidence.csv'
submission_final.to_csv(full_submission_path, index=False)
print(f"\n✓ Full submission with confidence saved: {full_submission_path}")
print(f"  Columns: filename, label, confidence_tier, agreement_score, prediction_std, interval_lower, interval_upper, interval_width")

# Save competition format (filename, label only)
competition_submission = submission_final[['filename', 'label']].copy()
competition_submission_path = 'submission_final.csv'
competition_submission.to_csv(competition_submission_path, index=False)
print(f"\n✓ Competition format submission saved: {competition_submission_path}")
print(f"  Columns: filename, label")

# Display sample predictions from each tier
print(f"\n=== SAMPLE PREDICTIONS BY TIER ===")

# HIGH confidence samples
high_samples = submission_final[submission_final['confidence_tier'] == 'TRUST'].head(5)
if len(high_samples) > 0:
    print(f"\nHIGH Confidence (TRUST) - Sample 5:")
    for _, row in high_samples.iterrows():
        print(f"  {row['filename']}: {row['label']:.4f} (agreement: {row['agreement_score']:.4f}, std: {row['prediction_std']:.4f})")

# LOW confidence samples  
low_samples = submission_final[submission_final['confidence_tier'] == 'FLAG'].head(5)
if len(low_samples) > 0:
    print(f"\nLOW Confidence (FLAG) - Sample 5:")
    for _, row in low_samples.iterrows():
        print(f"  {row['filename']}: {row['label']:.4f} (agreement: {row['agreement_score']:.4f}, std: {row['prediction_std']:.4f})")

# Summary stats by tier
print(f"\n=== SUMMARY BY TIER ===")
tier_summary = submission_final.groupby('confidence_tier').agg({
    'label': ['count', 'mean', 'std', 'min', 'max'],
    'agreement_score': 'mean',
    'prediction_std': 'mean',
    'interval_width': 'mean'
}).round(4)
print(tier_summary)

print(f"\n=== FINAL RECOMMENDATIONS ===")
print(f"\n1. PRIMARY SUBMISSION: submission_final.csv")
print(f"   - Uses voting ensemble predictions (best CV RMSE: 0.688)")
print(f"   - {trust_count} high-confidence predictions")
print(f"   - Expected test RMSE: 0.70-0.80")
print(f"   - Expected MAE: {overall_expected_mae:.3f}")

print(f"\n2. QUALITY FLAGS:")
print(f"   - TRUST ({trust_count} samples): Use as-is, expected best performance")
print(f"   - FLAG ({flag_count} samples): High uncertainty, may contribute more to error")

print(f"\n3. CONFIDENCE METADATA:")
print(f"   - Full file includes confidence scores for analysis")
print(f"   - Agreement scores indicate model consensus")
print(f"   - Prediction intervals show uncertainty ranges")

print(f"\n4. MODEL SELECTION:")
print(f"   - Using VOTING ENSEMBLE for all tiers")
print(f"   - Simple average of Ridge + RandomForest + GradientBoosting")
print(f"   - Best balance of accuracy and uncertainty quantification")

print("\n✓ Final submission files generated successfully!")
