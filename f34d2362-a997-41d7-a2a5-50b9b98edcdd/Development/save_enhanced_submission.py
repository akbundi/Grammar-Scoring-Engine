import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("=== CREATING ENHANCED SUBMISSION FILE WITH CONFIDENCE ===\n")

# Create comprehensive submission DataFrame with all confidence metrics
enhanced_submission_voting = pd.DataFrame({
    'filename': test_df['filename'].values,
    'label': all_predictions_voting,
    'prediction_std': all_confidence_std,
    'model_agreement': all_agreement_scores,
    'interval_lower': all_interval_lower,
    'interval_upper': all_interval_upper,
    'interval_width': all_interval_width,
    'ridge_prediction': all_ridge_preds,
    'rf_prediction': all_rf_preds,
    'gb_prediction': all_gb_preds,
    'confidence_level': ['high' if a > 0.9 else 'medium' if a > 0.7 else 'low' 
                         for a in all_agreement_scores]
})

print("✓ Enhanced submission DataFrame created")
print(f"  • Columns: {list(enhanced_submission_voting.columns)}")
print(f"  • Shape: {enhanced_submission_voting.shape}")

# Save the full enhanced submission
enhanced_submission_path = 'submission_voting_with_confidence.csv'
enhanced_submission_voting.to_csv(enhanced_submission_path, index=False)

enhanced_file_size = len(enhanced_submission_voting.to_csv(index=False).encode())

print(f"\n✓ Enhanced submission saved: {enhanced_submission_path}")
print(f"  • File size: {enhanced_file_size:,} bytes")
print(f"  • Samples: {len(enhanced_submission_voting)}")

# Also create the standard competition submission (filename, label only)
competition_submission_voting = enhanced_submission_voting[['filename', 'label']].copy()
competition_submission_path = 'submission_voting.csv'
competition_submission_voting.to_csv(competition_submission_path, index=False)

competition_file_size = len(competition_submission_voting.to_csv(index=False).encode())

print(f"\n✓ Competition submission saved: {competition_submission_path}")
print(f"  • File size: {competition_file_size:,} bytes")
print(f"  • Samples: {len(competition_submission_voting)}")

# Display sample of enhanced submission
print("\n=== SAMPLE OF ENHANCED SUBMISSION ===")
print("\nFirst 5 samples:")
print(enhanced_submission_voting.head())

print("\n\nSamples with HIGH confidence:")
high_conf_samples = enhanced_submission_voting[enhanced_submission_voting['confidence_level'] == 'high'].head(3)
print(high_conf_samples)

print("\n\nSamples with LOW confidence:")
low_conf_samples = enhanced_submission_voting[enhanced_submission_voting['confidence_level'] == 'low'].head(3)
print(low_conf_samples)

# Statistical summary
print("\n=== PREDICTION & CONFIDENCE SUMMARY ===")
print(f"\nPrediction Statistics:")
print(f"  • Mean: {enhanced_submission_voting['label'].mean():.4f}")
print(f"  • Std: {enhanced_submission_voting['label'].std():.4f}")
print(f"  • Min: {enhanced_submission_voting['label'].min():.4f}")
print(f"  • Max: {enhanced_submission_voting['label'].max():.4f}")
print(f"  • Median: {enhanced_submission_voting['label'].median():.4f}")

print(f"\nModel Agreement Statistics:")
print(f"  • Mean: {enhanced_submission_voting['model_agreement'].mean():.4f}")
print(f"  • Std: {enhanced_submission_voting['model_agreement'].std():.4f}")
print(f"  • Min: {enhanced_submission_voting['model_agreement'].min():.4f}")
print(f"  • Max: {enhanced_submission_voting['model_agreement'].max():.4f}")

print(f"\nPrediction Interval Statistics:")
print(f"  • Mean width: {enhanced_submission_voting['interval_width'].mean():.4f}")
print(f"  • Std width: {enhanced_submission_voting['interval_width'].std():.4f}")
print(f"  • Min width: {enhanced_submission_voting['interval_width'].min():.4f}")
print(f"  • Max width: {enhanced_submission_voting['interval_width'].max():.4f}")

print(f"\nConfidence Level Breakdown:")
confidence_counts = enhanced_submission_voting['confidence_level'].value_counts()
for level in ['high', 'medium', 'low']:
    count = confidence_counts.get(level, 0)
    pct = (count / len(enhanced_submission_voting)) * 100
    print(f"  • {level.capitalize()}: {count} samples ({pct:.1f}%)")

# Model-specific statistics
print(f"\nIndividual Model Predictions:")
print(f"  • Ridge: {enhanced_submission_voting['ridge_prediction'].mean():.4f} ± {enhanced_submission_voting['ridge_prediction'].std():.4f}")
print(f"  • RF: {enhanced_submission_voting['rf_prediction'].mean():.4f} ± {enhanced_submission_voting['rf_prediction'].std():.4f}")
print(f"  • GB: {enhanced_submission_voting['gb_prediction'].mean():.4f} ± {enhanced_submission_voting['gb_prediction'].std():.4f}")
print(f"  • Voting Ensemble: {enhanced_submission_voting['label'].mean():.4f} ± {enhanced_submission_voting['label'].std():.4f}")

print("\n" + "="*80)
print("✓ VOTING ENSEMBLE SUBMISSION WITH CONFIDENCE SCORES COMPLETE!")
print("="*80)
print("\nFiles created:")
print(f"  1. {enhanced_submission_path} - Full submission with all confidence metrics")
print(f"  2. {competition_submission_path} - Standard competition format")
print("\nKey Metrics:")
print(f"  • Total samples: {len(enhanced_submission_voting)}")
print(f"  • Mean prediction: {enhanced_submission_voting['label'].mean():.4f}")
print(f"  • Mean confidence: {enhanced_submission_voting['model_agreement'].mean():.4f}")
print(f"  • High confidence samples: {confidence_counts.get('high', 0)}")
